#!/usr/bin/env python3
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
LLAMA_GGUF_PY = os.environ.get("KLD27_LLAMA_TREE", "/home/alice/wt-llama-dflash2") + "/gguf-py"
if LLAMA_GGUF_PY not in sys.path:
    sys.path.insert(0, LLAMA_GGUF_PY)

NK, NVK, HV = 16, 3, 128
IQ_BLOCK = {"IQ4_XS": 136, "IQ3_S": 110, "IQ3_XXS": 98}
REL_BAND = {"IQ4_XS": (0.05, 0.14), "IQ3_S": (0.08, 0.22), "IQ3_XXS": (0.10, 0.27)}
COS_MIN = 0.97


def md5_of(buf) -> str:
    return hashlib.md5(np.ascontiguousarray(buf)).hexdigest()


class FileView:
    def __init__(self, path: Path):
        from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B

        self.B = B
        self.path = path
        self.directory, self.poff = B.parse_container(path)
        self.objs = {o["name"]: o for o in self.directory["objects"] if "offset" in o}
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def payload(self, name: str) -> np.ndarray:
        o = self.objs[name]
        return self.mm[self.poff + o["offset"]: self.poff + o["offset"] + o["bytes"]]

    def tensor(self, name: str) -> torch.Tensor:
        o = self.objs[name]
        raw = np.array(self.payload(name))
        if o["format"] == "BF16":
            return torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).reshape(o["shape"])
        if o["format"] == "FP32":
            return torch.from_numpy(raw.view(np.float32)).reshape(o["shape"])
        raise ValueError(o["format"])


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def rel_rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float(((a.double() - ref.double()) ** 2).sum().sqrt() / (ref.double() ** 2).sum().sqrt().clamp_min(1e-30))


def audit_controls(fv: FileView, reader) -> dict:
    hf = lambda n: reader.get(n)
    rules = [
        ("text/layers/%d/input_norm", "model.language_model.layers.%d.input_layernorm.weight", None, "id"),
        ("text/layers/%d/post_attention_norm", "model.language_model.layers.%d.post_attention_layernorm.weight", None, "id"),
        ("text/layers/%d/gdn/a_log", "model.language_model.layers.%d.linear_attn.A_log", "gdn", "fp32"),
        ("text/layers/%d/gdn/dt_bias", "model.language_model.layers.%d.linear_attn.dt_bias", "gdn", "fp32"),
        ("text/layers/%d/gdn/convolution", "model.language_model.layers.%d.linear_attn.conv1d.weight", "gdn", "squeeze_T"),
        ("text/layers/%d/gdn/a_projection", "model.language_model.layers.%d.linear_attn.in_proj_a.weight", "gdn", "id"),
        ("text/layers/%d/gdn/b_projection", "model.language_model.layers.%d.linear_attn.in_proj_b.weight", "gdn", "id"),
        ("text/layers/%d/gdn/norm", "model.language_model.layers.%d.linear_attn.norm.weight", "gdn", "id"),
        ("text/layers/%d/attention/query_norm", "model.language_model.layers.%d.self_attn.q_norm.weight", "attn", "id"),
        ("text/layers/%d/attention/key_norm", "model.language_model.layers.%d.self_attn.k_norm.weight", "attn", "id"),
    ]
    singles = [("text/final_norm", "model.language_model.norm.weight", "id"), ("mtp/final_norm", "mtp.norm.weight", "id"), ("mtp/embedding_norm", "mtp.pre_fc_norm_embedding.weight", "id"),
               ("mtp/hidden_norm", "mtp.pre_fc_norm_hidden.weight", "id"), ("mtp/layer/input_norm", "mtp.layers.0.input_layernorm.weight", "id"),
               ("mtp/layer/post_attention_norm", "mtp.layers.0.post_attention_layernorm.weight", "id"), ("mtp/layer/attention/query_norm", "mtp.layers.0.self_attn.q_norm.weight", "id"),
               ("mtp/layer/attention/key_norm", "mtp.layers.0.self_attn.k_norm.weight", "id")]
    todo = []
    for L in range(64):
        for en, hn, cls, tr in rules:
            if (cls == "gdn" and L % 4 == 3) or (cls == "attn" and L % 4 != 3):
                continue
            todo.append((en % L, hn % L, tr))
    todo += [(a, b, c) for a, b, c in singles]
    bad, n = [], 0
    for en, hn, tr in todo:
        if en not in fv.objs:
            bad.append((en, "missing in file"))
            continue
        e, h = fv.tensor(en), hf(hn)
        if tr == "fp32":
            h = h.float()
        elif tr == "squeeze_T":
            h = h.squeeze(1).T.contiguous()
        n += 1
        if tuple(h.shape) != tuple(e.shape) or h.dtype != e.dtype or not torch.equal(h, e):
            bad.append((en, "differs from BF16 source (%s)" % tr))
    return {"checked": n, "bad": bad, "pass": not bad and n > 0}


def keep_array(fv: FileView, bf16_dir: str) -> np.ndarray:
    ent = fv.objs["frontend/tokenizer.json"]
    pruned = json.loads(bytes(fv.mm[fv.poff + ent["offset"]: fv.poff + ent["offset"] + ent["bytes"]]))
    official = json.load(open(os.path.join(bf16_dir, "tokenizer.json")))
    inv = {i: t for t, i in pruned["model"]["vocab"].items()}
    n_kept = len(inv)
    assert sorted(inv) == list(range(n_kept)), "pruned vocab ids are not contiguous"
    ov = official["model"]["vocab"]
    old = np.empty(n_kept + len(pruned["added_tokens"]), dtype=np.int64)
    for i in range(n_kept):
        old[i] = ov[inv[i]]
    oadded = {a["content"]: a["id"] for a in official["added_tokens"]}
    for a in pruned["added_tokens"]:
        old[a["id"]] = oadded[a["content"]]
    assert np.all(np.diff(old[:n_kept]) > 0), "kept rows not in ascending old-id order"
    assert list(old[n_kept:]) == list(range(248044, 248077)), "added block != official 248044..248076"
    return old


def decode_rows(fmt: str, rows_u8: np.ndarray) -> torch.Tensor:
    import gguf

    qt = getattr(gguf.GGMLQuantizationType, fmt)
    return torch.from_numpy(np.asarray(gguf.quants.dequantize(np.ascontiguousarray(rows_u8), qt)).reshape(rows_u8.shape[0], -1).astype(np.float32))


def sample_rows(n: int, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = set(rng.integers(0, n, size=count).tolist()) | {0, n - 1}
    return np.array(sorted(r))


def audit_iq(fv: FileView, reader, keep: np.ndarray, names: list[str], count: int, tag: str) -> dict:
    B = fv.B
    out, bad = {}, []
    for k, name in enumerate(names):
        o = fv.objs[name]
        fmt = o["format"]
        R, K = o["shape"]
        pay = fv.payload(name)
        row_bytes = K // 256 * IQ_BLOCK[fmt]
        rows_u8 = pay.reshape(R, row_bytes)
        tiled = o.get("layout", "").endswith("tiled-v")
        if name == "text/output_head":
            valid = len(keep)
            idx = sample_rows(valid, count, k)
            full = reader.get("lm_head.weight")
            src = full.index_select(0, torch.from_numpy(keep[idx])).float()
            pad_ok = not np.asarray(rows_u8[valid:]).any()
        else:
            idx = sample_rows(R, count, k)
            src = B.materialize_bf16(name, reader)[torch.from_numpy(idx)].float()
            pad_ok = True
        if tiled:
            src = src.reshape(src.shape[0], NK, NVK, HV).permute(0, 2, 1, 3).reshape(src.shape[0], K)
        dec = decode_rows(fmt, rows_u8[idx])
        cs, rr = cosine(dec, src), rel_rms(dec, src)
        lo, hi = REL_BAND[fmt]
        ok = cs >= COS_MIN and lo <= rr <= hi and pad_ok
        out[name] = {"format": fmt, "layout": o.get("layout"), "cos": round(cs, 5), "rel_rms": round(rr, 4), "ok": ok}
        if not ok:
            bad.append((name, "cos %.4f rel_rms %.4f pad_ok %s (band %s)" % (cs, rr, pad_ok, (lo, hi))))
    return {"objects": len(names), "bad": bad, "pass": not bad, "detail": out, "tag": tag}


def audit_embedding(fv: FileView, reader, keep: np.ndarray) -> dict:
    B = fv.B
    o = fv.objs["text/token_embedding"]
    R, K = o["shape"]
    full = reader.get("model.language_model.embed_tokens.weight")
    t0 = time.time()
    fmt = o["format"]
    if fmt == "Q3G64_F16S":
        w = torch.zeros((R, K), dtype=full.dtype)
        w[: len(keep)] = full.index_select(0, torch.from_numpy(keep))
        codes, scales, se, sr = B.quantize_q3(w, "mse")
        payload = B.encode_q3_payload(codes, scales, (R, K))
        rel = (se / sr) ** 0.5
    else:
        from tools.artifact import layouts as L
        from tools.artifact import numeric as N
        from tools.convert.qwen3_8_27b import emb_overlay_bf16 as E

        spec = N.QUANT_FORMATS[fmt]
        codes, scales = E.quantize_table(full, keep, R, K, spec)
        payload = L.encode_row_split(codes, scales, spec, (R, K))
        se = sr = 0.0
        for r0, r1, dec in E.decode_chunks(payload, spec, R, K):
            src = E._source_rows(full, keep, r0, r1, K)
            se += float(((dec.double() - src.double()) ** 2).sum())
            sr += float((src.double() ** 2).sum())
        rel = (se / sr) ** 0.5
    have = bytes(fv.payload("text/token_embedding"))
    same = payload == have
    return {"pass": same, "format": fmt, "rel_rms_direct": round(rel, 5), "bytes": len(have), "md5_file": hashlib.md5(have).hexdigest()[:16], "md5_rebuilt": hashlib.md5(payload).hexdigest()[:16],
            "seconds": round(time.time() - t0)}


def audit_vision(fv: FileView, bf16_dir: str) -> dict:
    from tools.convert.common.safetensors import ShardReader
    from tools.convert.qwen3_6.common.conversion import encode_tensor_payload
    from tools.convert.qwen3_6.common.inventory import build_vision_specs
    from tools.convert.qwen3_6.common.recipe import build_vision_recipes, materialize_recipe

    recipes = build_vision_recipes(5120)
    specs = build_vision_specs(5120)
    by = {r.object_name: r for r in recipes}
    bad, n = [], 0
    t0 = time.time()
    with ShardReader(bf16_dir) as rd:
        for spec in specs:
            w = materialize_recipe(by[spec.name], rd)
            pay = encode_tensor_payload(w, spec, "cpu")
            n += 1
            if spec.name not in fv.objs or bytes(fv.payload(spec.name)) != pay:
                bad.append(spec.name)
    return {"checked": n, "bad": bad[:20], "bad_count": len(bad), "pass": not bad and n == 333, "seconds": round(time.time() - t0)}


def audit_frontend(fv: FileView, bf16_dir: str) -> dict:
    name = "frontend/chat_template.jinja"
    if name not in fv.objs:
        return {"pass": False, "why": "no chat template in the file"}
    have = bytes(fv.payload(name))
    want = open(os.path.join(bf16_dir, "chat_template.jinja"), "rb").read()
    return {"pass": have == want, "bytes": len(have), "official_bytes": len(want)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--bf16-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--same-head-as")
    ap.add_argument("--skip-embedding", action="store_true")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--sample-rows", type=int, default=48)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    fv = FileView(Path(a.file))
    B = fv.B
    reader = B.LocalSafetensors(a.bf16_dir)
    t0 = time.time()
    rep = {"file": a.file, "bf16_dir": a.bf16_dir, "identity": fv.directory.get("identity"), "classes": {}}
    verified = Path(a.bf16_dir) / "VERIFIED.json"
    rep["source_revision"] = json.loads(verified.read_text()).get("revision") if verified.exists() else None
    keep = keep_array(fv, a.bf16_dir)
    rep["classes"]["controls"] = audit_controls(fv, reader)
    print("controls: %s (%d checked)" % ("PASS" if rep["classes"]["controls"]["pass"] else "FAIL", rep["classes"]["controls"]["checked"]), flush=True)
    text_iq = sorted(n for n, o in fv.objs.items() if n.startswith("text/") and o.get("format") in IQ_BLOCK)
    other_text = sorted(n for n, o in fv.objs.items() if n.startswith("text/") and o.get("kind") == "tensor" and o.get("format") in ("MXFP4V2", "NVFP4", "MXFP4"))
    rep["classes"]["iq_text"] = audit_iq(fv, reader, keep, text_iq, a.sample_rows, "text")
    rep["classes"]["iq_text"]["not_iq_big_text_objects"] = other_text
    ok_iq = rep["classes"]["iq_text"]["pass"] and len(text_iq) == 257 and not other_text
    rep["classes"]["iq_text"]["pass"] = ok_iq
    print("iq_text: %s (%d objects, non-IQ big text objects left: %d)" % ("PASS" if ok_iq else "FAIL", len(text_iq), len(other_text)), flush=True)
    mtp_iq = sorted(n for n, o in fv.objs.items() if n.startswith("mtp/") and o.get("format") in IQ_BLOCK)
    rep["classes"]["mtp"] = audit_iq(fv, reader, keep, mtp_iq, a.sample_rows, "mtp")
    if a.same_head_as:
        ov = FileView(Path(a.same_head_as))
        same = {n: (n in ov.objs and md5_of(fv.payload(n)) == md5_of(ov.payload(n))) for n in sorted(n for n in fv.objs if n.startswith("mtp/"))}
        rep["classes"]["mtp"]["same_head_as"] = {"file": a.same_head_as, "equal": sum(same.values()), "of": len(same), "differing": [n for n, v in same.items() if not v]}
        rep["classes"]["mtp"]["pass"] = rep["classes"]["mtp"]["pass"] and all(same.values())
    rep["classes"]["mtp"]["pass"] = rep["classes"]["mtp"]["pass"] and len(mtp_iq) == 5
    print("mtp: %s (%d IQ linears%s)" % ("PASS" if rep["classes"]["mtp"]["pass"] else "FAIL", len(mtp_iq), "; same head as the reference file: %s" % rep["classes"]["mtp"].get("same_head_as", {}).get("equal", "n/a")), flush=True)
    if not a.skip_embedding:
        rep["classes"]["embedding"] = audit_embedding(fv, reader, keep)
        print("embedding: %s %s" % ("PASS" if rep["classes"]["embedding"]["pass"] else "FAIL", {k: v for k, v in rep["classes"]["embedding"].items() if k != "pass"}), flush=True)
    if not a.skip_vision:
        rep["classes"]["vision"] = audit_vision(fv, a.bf16_dir)
        print("vision: %s (%d re-encoded, %d differ)" % ("PASS" if rep["classes"]["vision"]["pass"] else "FAIL", rep["classes"]["vision"]["checked"], rep["classes"]["vision"]["bad_count"]), flush=True)
    rep["classes"]["frontend"] = audit_frontend(fv, a.bf16_dir)
    print("frontend (chat template): %s" % ("PASS" if rep["classes"]["frontend"]["pass"] else "FAIL"), flush=True)
    rep["pass"] = all(c["pass"] for c in rep["classes"].values())
    rep["seconds"] = round(time.time() - t0)
    json.dump(rep, open(a.out, "w"), indent=1, default=str)
    print("LINEAGE %s in %ds -> %s" % ("PASS" if rep["pass"] else "FAIL", rep["seconds"], a.out), flush=True)
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
