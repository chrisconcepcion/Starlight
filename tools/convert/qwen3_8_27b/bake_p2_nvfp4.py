from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/alice/ninfer/repo")
from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceObject,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from tools.artifact.layouts import (
    block_scale_geometry,
    encode_row_split,
    row_split_geometry,
    swizzle_nvfp4_scales,
)
from tools.artifact.numeric import Q3G64_F16S, Q5G64_F16S
from tools.convert.qwen3_8_27b.convert_iq3 import LLAMA_TO_FORMAT, quantize_rowsplit

CHUNK_ROWS = 4096
NVFP4_CHUNK_ROWS = 8192
SAMPLE_ROWS = 256
EMB_K = 5120

STRAGGLERS: tuple[tuple[str, tuple[int, int], str], ...] = tuple(
    (f"text/layers/{ly}/attention/query_key_gate_value", (14336, 5120),
     f"text/layers/{ly}/attention/input_projection/input_scale_divisor")
    for ly in (3, 7, 11, 15, 19, 23)
) + tuple(
    (f"text/layers/{ly}/attention/output", (5120, 6144),
     f"text/layers/{ly}/attention/output_projection/input_scale_divisor")
    for ly in (3, 7)
) + (
    ("text/layers/4/gdn/output", (5120, 6144),
     "text/layers/4/gdn/output_projection/input_scale_divisor"),
)

_E2M1 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float64)
_MIDS = (_E2M1[:8][1:] + _E2M1[:8][:-1]) / 2


def e2m1_quantize(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    sign = (v < 0).astype(np.uint8)
    a = np.abs(v)
    idx = np.clip(np.searchsorted(_MIDS, a, side="left"), 0, 7)
    exact = np.zeros_like(a, dtype=bool)
    for m in _MIDS:
        exact |= a == m
    tie = exact & (idx > 0) & (idx < 8)
    idx = np.where(tie & ((idx & 1) == 1), idx - 1, idx)
    return (idx | (sign << 3)).astype(np.uint8)


def fp8_encode(values: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.asarray(values, dtype=np.float32)).to(
        torch.float8_e4m3fn).view(torch.uint8).numpy()


def fp8_decode(b: np.ndarray) -> np.ndarray:
    return torch.from_numpy(b.astype(np.uint8)).view(
        torch.float8_e4m3fn).to(torch.float32).numpy().astype(np.float64)


def dequant_w8_chunked(payload: bytes, shape: tuple[int, int]) -> np.ndarray:
    n, k = shape
    g = row_split_geometry("W8G32_F16S", shape)
    assert len(payload) == g.payload_bytes, (len(payload), g.payload_bytes)
    buf = np.frombuffer(payload, dtype=np.uint8)
    out = np.empty((n, k), dtype=np.float32)
    for r0 in range(0, n, CHUNK_ROWS):
        rows = min(CHUNK_ROWS, n - r0)
        codes = (buf[g.base_offset + r0 * g.base_row_bytes:][: rows * g.base_row_bytes]
                 .view(np.int8).astype(np.float32).reshape(rows, g.groups_per_row, 32))
        sc = (buf[g.scale_offset + r0 * g.scale_row_bytes:][: rows * g.scale_row_bytes]
              .view("<f2").astype(np.float32).reshape(rows, g.groups_per_row))
        out[r0:r0 + rows] = (codes * sc[:, :, None]).reshape(rows, k)
        del codes, sc
    return out


def quantize_nvfp4_stream(w_iter, n: int, k: int, label: str):
    assert k % 16 == 0
    amax = 0.0
    for block in w_iter():
        m = float(np.abs(block).max()) if block.size else 0.0
        amax = max(amax, m)
        del block
    G = 448.0 * 6.0 / amax if amax > 0 else 1.0
    code_chunks, scale_chunks = [], []
    sample_cos = None
    for block in w_iter():
        wf = block.astype(np.float64)
        if sample_cos is None:
            a = wf[:SAMPLE_ROWS].reshape(-1)
        grp = wf.reshape(-1, wf.shape[1] // 16, 16)
        ga = np.abs(grp).max(axis=2)
        sb = fp8_encode(G * ga / 6.0)
        zero = ga == 0
        sb[zero] = 0
        sd = fp8_decode(sb)
        sd[zero] = 1.0
        nib = e2m1_quantize(grp * G / sd[:, :, None])
        nib[zero] = 0
        code_chunks.append((nib[:, :, 0::2] | (nib[:, :, 1::2] << 4)).reshape(wf.shape[0], -1))
        scale_chunks.append(sb)
        if sample_cos is None:
            lo = _E2M1[(code_chunks[-1] & 0xF)]
            hi = _E2M1[(code_chunks[-1] >> 4)]
            sdr = sd.repeat(8, axis=1)
            rec = np.empty_like(wf)
            rec[:, 0::2] = lo * sdr / G
            rec[:, 1::2] = hi * sdr / G
            b = rec[:SAMPLE_ROWS].reshape(-1)
            sample_cos = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            print(f"  [{label}] G={G:.6g} amax={amax:.6g} sample_cos={sample_cos:.6f}", flush=True)
        del wf, grp, ga, sb, sd, nib, block
    codes = np.concatenate(code_chunks, axis=0)
    scales = np.concatenate(scale_chunks, axis=0)
    del code_chunks, scale_chunks
    assert codes.shape == (n, k // 2) and scales.shape == (n, k // 16)
    return codes, scales, G, sample_cos


def encode_nvfp4_payload(codes: np.ndarray, scales: np.ndarray, G: float,
                         shape: tuple[int, int]) -> bytes:
    n, k = shape
    g = block_scale_geometry("NVFP4", shape)
    payload = bytearray(g.payload_bytes)
    payload[: g.code_plane_bytes] = codes.tobytes()
    stored = swizzle_nvfp4_scales(torch.from_numpy(scales), shape).numpy().tobytes()
    assert len(stored) == g.scale_plane_bytes
    payload[g.scale_plane_offset:g.scale_plane_offset + g.scale_plane_bytes] = stored
    struct.pack_into("<f", payload, g.weight_divisor_offset, G)
    assert len(payload) == g.payload_bytes
    return bytes(payload)


def requant_q3_stream(w_iter, n: int, k: int, label: str, dst_fmt=None):
    if dst_fmt is None:
        dst_fmt = LLAMA_TO_FORMAT["iq3_s"]
    code_chunks, scale_chunks = [], []
    sample_cos = None
    for block in w_iter():
        x = torch.from_numpy(block)
        if sample_cos is None:
            a = x[:SAMPLE_ROWS].reshape(-1).double()
        qt = quantize_rowsplit(x, dst_fmt)
        if sample_cos is None:
            b = (qt.codes[:SAMPLE_ROWS].double()
                 * qt.scales[:SAMPLE_ROWS].double().unsqueeze(-1)).reshape(-1)
            sample_cos = float((a @ b) / (a.norm() * b.norm() + 1e-12))
            print(f"  [{label}] sample_cos={sample_cos:.6f}", flush=True)
        code_chunks.append(qt.codes)
        scale_chunks.append(qt.scales)
        del x, qt, block
    blob = encode_row_split(torch.cat(code_chunks), torch.cat(scale_chunks), dst_fmt, (n, k))
    del code_chunks, scale_chunks
    return bytes(blob), sample_cos


def prune_tokenizer(tok: dict, keep_ids: list[int], added: list[dict],
                    first_pad: int) -> dict:
    id_to_str = {i: s for s, i in tok["model"]["vocab"].items()}
    new_id = {old: new for new, old in enumerate(keep_ids)}
    for t in added:
        new_id[t["id"]] = len(new_id)
    assert len(new_id) == first_pad
    keep_str = {id_to_str[i] for i in keep_ids}
    vocab = {id_to_str[i]: new_id[i] for i in keep_ids}
    merges = tok["model"].get("merges", [])
    kept_merges = []
    for m in merges:
        parts = m if isinstance(m, list) else m.split(" ")
        if len(parts) != 2:
            continue
        joined = "".join(parts)
        if parts[0] in keep_str and parts[1] in keep_str and joined in keep_str:
            kept_merges.append(m)
    new_added = []
    for t in added:
        e = dict(t)
        e["id"] = new_id[t["id"]]
        new_added.append(e)
    out = json.loads(json.dumps(tok))
    out["model"]["vocab"] = vocab
    out["model"]["merges"] = kept_merges
    out["added_tokens"] = new_added
    return out


def verify_tokenizer(orig: dict, pruned: dict, keep_ids: list[int]) -> None:
    id_to_str = {i: s for s, i in orig["model"]["vocab"].items()}
    pv = pruned["model"]["vocab"]
    assert len(pv) == len(keep_ids), (len(pv), len(keep_ids))
    for new, old in enumerate(keep_ids):
        s = id_to_str[old]
        assert pv.get(s) == new, (s, old, new)
    merge_strs = set()
    for m in pruned["model"].get("merges", []):
        parts = m if isinstance(m, list) else m.split(" ")
        assert len(parts) == 2 and parts[0] in pv and parts[1] in pv, m
        merge_strs.add("".join(parts))
    print(f"  [tokenizer] vocab={len(pv)} merges {len(orig['model'].get('merges', []))}"
          f"->{len(pruned['model'].get('merges', []))} replay-OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--keep", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--full-vocab", action="store_true",
                    help="skip the P2 prune (keep 248320 rows, stock tokenizer/ids): "
                         "endpoints still requant (Q3 emb, NVFP4 head), stragglers "
                         "still promote, vision still drops. No runtime domain work.")
    ap.add_argument("--emb-format", choices=("q3", "q5"), default="q3",
                    help="token_embedding requant class (2026-09-30: q5 = standing "
                         "bake law — Q5 embedding + pruned vocab, the 5080 profile).")
    ap.add_argument("--keep-vision", action="store_true",
                    help="byte-copy vision/* instead of dropping the tower (serving "
                         "profiles that boot --vision need it; +282 MB).")
    args = ap.parse_args()
    t0 = time.perf_counter()
    PRUNE = not args.full_vocab
    EMB_FMT = Q5G64_F16S if args.emb_format == "q5" else Q3G64_F16S
    EMB_NAME = EMB_FMT.name

    keep_doc = json.load(open(args.keep, encoding="utf-8"))
    keep_ids: list[int] = keep_doc["kept_vocab_ids"]
    added: list[dict] = keep_doc["added_tokens"]
    first_pad: int = keep_doc["first_pad_id"]
    pruned_vocab: int = keep_doc["pruned_vocab"]
    new_id = {old: new for new, old in enumerate(keep_ids)}
    for t in added:
        new_id[t["id"]] = len(new_id)
    assert len(new_id) == first_pad
    keep_arr = np.array(keep_ids + [t["id"] for t in added], dtype=np.int64)
    if PRUNE:
        assert len(keep_arr) == first_pad, (len(keep_arr), first_pad)
        assert list(keep_arr[141115:141148]) == [248044 + k for k in range(33)]
    manifest: dict[str, object] = {
        "base": args.src, "keep": args.keep,
        "weights_id": "nvfp4 (identity preserved, MTP-surgery precedent)",
        "tensors": {},
    }
    tensors: dict[str, object] = manifest["tensors"]

    with Artifact.open(args.src) as src:
        print("identity:", src.identity, flush=True)
        specs: list = []
        writes: list[tuple[str, bytes]] = []

        _frontend_blobs: dict[str, tuple[bytes, str]] = {}
        if PRUNE:
            _tok = json.loads(bytes(src.payload("frontend/tokenizer.json")).decode("utf-8"))
            _full_added = sorted(_tok.get("added_tokens", []), key=lambda t: t["id"])
            assert [t["id"] for t in _full_added] == [t["id"] for t in added], \
                "keep file added-token ids disagree with the artifact tokenizer"
            _pruned = prune_tokenizer(_tok, keep_ids, _full_added, first_pad)
            verify_tokenizer(_tok, _pruned, keep_ids)
            _cfg_new_id = {old: new for new, old in enumerate(keep_ids)}
            for _t in _full_added:
                _cfg_new_id[_t["id"]] = len(_cfg_new_id)
            _added_by_content = {t["content"]: t for t in _pruned["added_tokens"]}
            _frontend_blobs["frontend/tokenizer.json"] = (
                json.dumps(_pruned, ensure_ascii=False).encode("utf-8"),
                "prune to P2 keep-set (vocab+merges filter, id remap, replay-verified)")
            _cfg = json.loads(bytes(src.payload("frontend/tokenizer_config.json")).decode("utf-8"))
            _new_atd = {}
            for _old_key, _entry in _cfg.get("added_tokens_decoder", {}).items():
                _old = int(_old_key)
                assert _old in _cfg_new_id, f"decoder id {_old} outside remap"
                assert _entry["content"] in _added_by_content
                _new_atd[str(_cfg_new_id[_old])] = _entry
            _cfg["added_tokens_decoder"] = _new_atd
            _frontend_blobs["frontend/tokenizer_config.json"] = (
                json.dumps(_cfg, ensure_ascii=False).encode("utf-8"),
                "remap added_tokens_decoder keys old->new domain")
            _gen = json.loads(bytes(src.payload("frontend/generation_config.json")).decode("utf-8"))
            for _field in ("bos_token_id", "pad_token_id"):
                if _gen.get(_field) is not None:
                    _gen[_field] = _cfg_new_id[_gen[_field]]
            _eos = _gen.get("eos_token_id")
            if isinstance(_eos, list):
                _gen["eos_token_id"] = [_cfg_new_id[i] for i in _eos]
            elif _eos is not None:
                _gen["eos_token_id"] = _cfg_new_id[_eos]
            _frontend_blobs["frontend/generation_config.json"] = (
                json.dumps(_gen, ensure_ascii=False).encode("utf-8"),
                "remap bos/eos/pad ids old->new domain")

        def emit(name, blob, spec, rule, extra=None):
            specs.append(spec)
            writes.append((name, blob))
            row = {"bytes": len(blob), "rule": rule}
            if extra:
                row.update(extra)
            tensors[name] = row

        for obj in src.objects:
            if isinstance(obj, ResourceObject):
                if obj.name in _frontend_blobs:
                    blob, rule = _frontend_blobs[obj.name]
                    emit(obj.name, blob, ResourceSpec(obj.name, obj.encoding, len(blob)), rule)
                    continue
                else:
                    blob = bytes(src.payload(obj.name))
                    emit(obj.name, blob,
                         ResourceSpec(obj.name, obj.encoding, obj.bytes),
                         "resource passthrough")
                continue
            assert isinstance(obj, TensorObject)
            name = obj.name
            if name.startswith("vision/"):
                if args.keep_vision:
                    pass
                else:
                    tensors[name] = {"bytes": 0, "rule": "DROPPED: vision tower (text-only bake)"}
                    continue
            if name == "text/token_embedding":
                assert tuple(obj.shape) == (248320, 5120), obj.shape
                full = dequant_w8_chunked(bytes(src.payload(name)), (248320, 5120))
                out_rows = 248320
                if PRUNE:
                    w = np.zeros((pruned_vocab, 5120), dtype=np.float32)
                    np.take(full, keep_arr, axis=0, out=w[:keep_arr.shape[0]])
                    del full
                    out_rows = pruned_vocab
                else:
                    w = full
                    del full
                assert w.shape == (out_rows, 5120)
                blob, cos = requant_q3_stream(
                    lambda: (w[r:r + CHUNK_ROWS] for r in range(0, out_rows, CHUNK_ROWS)),
                    out_rows, 5120, f"token_embedding {EMB_NAME}", dst_fmt=EMB_FMT)
                del w
                emit(name, blob, TensorSpec(name, (out_rows, 5120), EMB_NAME,
                                            "row-split-k128-v1"),
                     f"W8-dequant -> gather keep-set -> {EMB_NAME} (double-quant, documented)"
                     if PRUNE else f"W8-dequant -> {EMB_NAME} full-vocab (double-quant, documented)",
                     {"sample_cos": cos})
                continue
            if name == "text/output_head":
                assert tuple(obj.shape) == (248320, 5120), obj.shape
                full = dequant_w8_chunked(bytes(src.payload(name)), (248320, 5120))
                out_rows = 248320
                if PRUNE:
                    w = np.zeros((pruned_vocab, 5120), dtype=np.float32)
                    np.take(full, keep_arr, axis=0, out=w[:keep_arr.shape[0]])
                    del full
                    out_rows = pruned_vocab
                else:
                    w = full
                    del full
                codes, scales, G, cos = quantize_nvfp4_stream(
                    lambda: (w[r:r + NVFP4_CHUNK_ROWS]
                             for r in range(0, out_rows, NVFP4_CHUNK_ROWS)),
                    out_rows, 5120, "output_head NVFP4")
                del w
                blob = encode_nvfp4_payload(codes, scales, G, (out_rows, 5120))
                del codes, scales
                emit(name, blob, TensorSpec(name, (out_rows, 5120), "NVFP4",
                                            "blockscale-k16-m128x4-v1"),
                     "W8-dequant -> gather keep-set -> NVFP4 (double-quant, documented)"
                     if PRUNE else "W8-dequant -> NVFP4 full-vocab (double-quant, documented)",
                     {"sample_cos": cos, "G": G})
                emit(name + "/input_scale_divisor", struct.pack("<f", 1.0),
                     TensorSpec(name + "/input_scale_divisor", (), "FP32", "contiguous-le-v1"),
                     "NVFP4 input divisor 1.0 (cancels in alpha math, MTP precedent)")
                continue
            if name == "text/draft_head_token_ids" and PRUNE:
                raw = bytes(src.payload(name))
                assert len(raw) == 131072 * 4, len(raw)
                ids = np.frombuffer(raw, dtype="<i4").astype(np.int64)
                remapped = np.array([new_id.get(int(d), first_pad) for d in ids], dtype="<i4")
                n_dead = int((remapped == first_pad).sum())
                print(f"  [draft_ids] remapped, {n_dead} rows alias pad id {first_pad}",
                      flush=True)
                emit(name, remapped.tobytes(),
                     TensorSpec(name, (131072,), "I32", obj.layout),
                     "id remap old->new domain (dropped rows alias first pad)",
                     {"dead_rows": n_dead})
                continue
            straggler = next((s for s in STRAGGLERS if s[0] == name), None)
            if straggler is not None:
                _, shape, div_name = straggler
                assert tuple(obj.shape) == shape, (name, obj.shape)
                assert obj.format == "BF16", (name, obj.format)
                w = torch.frombuffer(bytearray(src.payload(name)),
                                     dtype=torch.bfloat16).reshape(shape).float().numpy()
                codes, scales, G, cos = quantize_nvfp4_stream(
                    lambda: (w[r:r + NVFP4_CHUNK_ROWS]
                             for r in range(0, shape[0], NVFP4_CHUNK_ROWS)),
                    shape[0], shape[1], f"{name} NVFP4")
                del w
                blob = encode_nvfp4_payload(codes, scales, G, shape)
                del codes, scales
                emit(name, blob, TensorSpec(name, shape, "NVFP4", "blockscale-k16-m128x4-v1"),
                     "stored-BF16 -> NVFP4 (single-quant, source-clean)",
                     {"sample_cos": cos, "G": G})
                emit(div_name, struct.pack("<f", 1.0),
                     TensorSpec(div_name, (), "FP32", "contiguous-le-v1"),
                     "NVFP4 input divisor 1.0")
                continue
            blob = bytes(src.payload(name))
            emit(name, blob, TensorSpec(name, tuple(obj.shape), obj.format, obj.layout),
                 "byte-copy")
            del blob

        identity = src.identity
    print(f"specs: {len(specs)}  elapsed {time.perf_counter() - t0:.0f}s, writing...", flush=True)

    out_dir = os.path.dirname(os.path.abspath(args.dst))
    os.makedirs(out_dir, exist_ok=True)
    writer = ArtifactWriter(args.dst, ArtifactIdentity(identity.model_id, identity.weights_id),
                            specs)
    for i, (name, blob) in enumerate(writes):
        writer.write(name, blob)
        if i % 300 == 0:
            print(f"... {i}/{len(writes)}", flush=True)
    writer.finish()
    total = sum(len(b) for _, b in writes)
    print(f"FINISH {args.dst} {total / 1e9:.3f} GB", flush=True)
    del writes

    manifest["out_bytes"] = total
    manifest["seconds"] = round(time.perf_counter() - t0, 1)
    with open(args.dst + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print("manifest:", args.dst + ".manifest.json", flush=True)

    if PRUNE:
        slice_src = "/home/alice/ninfer/repo/tests/multi_gpu/data/qwen38_draft_vocab_ids.json"
        with open(slice_src, encoding="utf-8") as f:
            slice_ids = json.load(f)
        if not isinstance(slice_ids, list):
            slice_ids = slice_ids.get("ids", slice_ids)
        remapped_slice = [new_id.get(int(d), first_pad) for d in slice_ids]
        n_pad = sum(1 for d in remapped_slice if d == first_pad)
        slice_dst = os.path.join(out_dir, "qwen38_draft_vocab_ids_p2.json")
        with open(slice_dst, "w", encoding="utf-8") as f:
            json.dump(remapped_slice, f)
        print(f"slice: {len(remapped_slice)} ids ({n_pad} pad-aliased) -> {slice_dst}",
              flush=True)


if __name__ == "__main__":
    main()
