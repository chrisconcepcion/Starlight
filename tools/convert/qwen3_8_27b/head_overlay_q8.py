#!/usr/bin/env python3
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import argparse
import copy
import hashlib
import json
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

FORMATS = ("Q6G64_F16S", "W8G32_F16S", "Q5G64_F16S")
ROW_CHUNK = 8192
OBJECT = "text/output_head"
HF_HEAD = "lm_head.weight"
GGUF_HEAD = "output.weight"
OFFICIAL_ROWS = 248320


def _spec(name: str):
    from tools.artifact import numeric as N

    return N.QUANT_FORMATS[name]


class Q8Source:

    def __init__(self, path: str, K: int):
        import gguf

        self.gguf = gguf
        rd = gguf.GGUFReader(path, "r")
        t = next(x for x in rd.tensors if x.name == GGUF_HEAD)
        if t.tensor_type != gguf.GGMLQuantizationType.Q8_0:
            raise SystemExit("head_overlay_q8: %s in %s is %s, not Q8_0" % (GGUF_HEAD, path, t.tensor_type.name))
        self.raw = np.asarray(t.data)
        assert self.raw.shape[0] == OFFICIAL_ROWS and int(t.shape[0]) == K, (self.raw.shape, t.shape)
        self.K = K
        self._rd = rd

    def rows(self, ids: np.ndarray) -> torch.Tensor:
        block = np.ascontiguousarray(self.raw[ids])
        deq = self.gguf.quants.dequantize(block, self.gguf.GGMLQuantizationType.Q8_0)
        return torch.from_numpy(np.ascontiguousarray(deq.astype(np.float32)).reshape(len(ids), self.K))


def source_rows(src: Q8Source, keep: np.ndarray, r0: int, r1: int, K: int) -> torch.Tensor:
    rows = torch.zeros((r1 - r0, K), dtype=torch.float32)
    hi = min(r1, len(keep))
    if r0 < hi:
        rows[: hi - r0] = src.rows(keep[r0:hi])
    return rows


def quantize_head(src: Q8Source, keep: np.ndarray, R: int, K: int, spec):
    from tools.convert.qwen3_8_27b.convert_iq3 import quantize_rowsplit

    codes, scales = [], []
    for r0 in range(0, R, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, R)
        qt = quantize_rowsplit(source_rows(src, keep, r0, r1, K), spec)
        codes.append(qt.codes.cpu())
        scales.append(qt.scales.cpu())
    return torch.cat(codes), torch.cat(scales)


def decode_chunks(payload: bytes, spec, R: int, K: int):
    from tools.artifact import layouts as L

    geometry = L.row_split_geometry(spec, (R, K))
    assert len(payload) == geometry.payload_bytes, (len(payload), geometry.payload_bytes)
    for r0 in range(0, R, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, R)
        planes = L.split_row_planes(payload, geometry, r0, r1 - r0)
        yield r0, r1, L.dequantize_row_split(planes, spec, (r1 - r0, K), dtype=torch.float32)


def md5_stream(mm: np.ndarray, off: int, n: int) -> str:
    h = hashlib.md5()
    pos = 0
    while pos < n:
        k = min(1 << 24, n - pos)
        h.update(mm[off + pos: off + pos + k].tobytes())
        pos += k
    return h.hexdigest()


def build(args) -> int:
    global OBJECT, GGUF_HEAD, HF_HEAD
    OBJECT, GGUF_HEAD, HF_HEAD = args.object, args.gguf_tensor, args.hf_tensor
    from tools.artifact import layouts as L
    from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B
    from tools.convert.qwen3_8_27b.bf16_lineage_audit import FileView, keep_array

    torch.set_num_threads(args.threads)
    base, out = Path(args.base), Path(args.out)
    spec = _spec(args.format)
    directory, poff = B.parse_container(base)
    old_by_name = {o["name"]: o for o in directory["objects"]}
    head = old_by_name[OBJECT]
    R, K = head["shape"]
    fv = FileView(base)
    keep = keep_array(fv, args.bf16_dir)
    assert len(keep) <= R and K == 5120, (len(keep), R, K)
    src = Q8Source(args.q8_gguf, K)
    t0 = time.time()
    print("base %s: head %s %s rows=%d (keep-set %d rows, pad rows %d)  -> %s from %s" % (base.name, head["format"], head["layout"], R, len(keep), R - len(keep), args.format, Path(args.q8_gguf).name), flush=True)
    codes, scales = quantize_head(src, keep, R, K, spec)
    payload = L.encode_row_split(codes, scales, spec, (R, K))
    geometry = L.row_split_geometry(spec, (R, K))
    assert len(payload) == geometry.payload_bytes
    print("quantized + encoded %d bytes (%.1f MB) in %.0f s" % (len(payload), len(payload) / 1e6, time.time() - t0), flush=True)

    se = sr = 0.0
    exact_bad = 0
    pad_nonzero = 0
    for r0, r1, dec in decode_chunks(payload, spec, R, K):
        s = source_rows(src, keep, r0, r1, K)
        se += float(((dec.double() - s.double()) ** 2).sum())
        sr += float((s.double() ** 2).sum())
        ref = (codes[r0:r1].float() * scales[r0:r1].float().unsqueeze(-1)).reshape(r1 - r0, -1)[:, :K]
        if not torch.equal(dec, ref):
            exact_bad += 1
        if r1 > len(keep):
            pad_nonzero += int((dec[max(0, len(keep) - r0):] != 0).sum())
    rel = (se / sr) ** 0.5
    print("decode check: relative RMS vs the Q8_0 source %.5f; chunks where decode != codes*scales: %d; non-zero pad entries: %d" % (rel, exact_bad, pad_nonzero), flush=True)
    if exact_bad or pad_nonzero:
        raise SystemExit("head_overlay_q8: the encoded payload does not decode to its own codes (layout bug) -- abort")

    rel_bf16 = rel_q8_bf16 = None
    try:
        reader = B.LocalSafetensors(args.bf16_dir)
        full = reader.get(HF_HEAD)
        assert tuple(full.shape) == (OFFICIAL_ROWS, K), full.shape
        rng = np.random.default_rng(11)
        sample = np.sort(rng.integers(0, len(keep), size=1024))
        s_q6 = s_q8 = s_ref = 0.0
        geo = geometry
        for r in sample:
            bf = full[int(keep[r])].double()
            q8 = src.rows(keep[int(r):int(r) + 1])[0].double()
            q6 = L.dequantize_row_split(L.split_row_planes(payload, geo, int(r), 1), spec, (1, K), dtype=torch.float32)[0].double()
            s_q6 += float(((q6 - bf) ** 2).sum())
            s_q8 += float(((q8 - bf) ** 2).sum())
            s_ref += float((bf ** 2).sum())
        rel_bf16, rel_q8_bf16 = (s_q6 / s_ref) ** 0.5, (s_q8 / s_ref) ** 0.5
        print("sampled rows (1024), relative RMS against the official BF16 lm_head: Q8_0 reference %.5f ; the new %s head %.5f" % (rel_q8_bf16, args.format, rel_bf16), flush=True)
    except Exception as e:
        print("BF16 comparison skipped: %s" % e, flush=True)

    new_dir = copy.deepcopy(directory)
    no_by_name = {o["name"]: o for o in new_dir["objects"]}
    nh = no_by_name[OBJECT]
    nh["format"] = args.format
    nh["layout"] = "row-split-k128-v1"
    nh["bytes"] = len(payload)
    cursor = 0
    for no in new_dir["objects"]:
        if "offset" in no:
            align = 1 if no.get("kind") == "resource" else B.OBJ_ALIGN
            cursor = (cursor + align - 1) // align * align
            no["offset"] = cursor
            cursor += no["bytes"]
    out_json = json.dumps(new_dir, ensure_ascii=False, separators=(",", ":")).encode()
    new_poff = (B.PREFIX.size + len(out_json) + B.PAYLOAD_ALIGNMENT - 1) // B.PAYLOAD_ALIGNMENT * B.PAYLOAD_ALIGNMENT
    total = new_poff + cursor
    base_total = base.stat().st_size
    print("output %d bytes (%+.3f GB vs base)" % (total, (total - base_total) / 1e9), flush=True)
    if args.dry_run:
        return 0
    st = os.statvfs(out.parent)
    if st.f_bavail * st.f_frsize < total + (2 << 30):
        raise SystemExit("not enough free space for output + 2 GiB margin (disk law: df first)")
    part = Path(str(out) + ".partial")
    mm = np.memmap(base, dtype=np.uint8, mode="r")
    with part.open("wb") as dst:
        dst.write(B.PREFIX.pack(B.MAGIC, len(out_json)))
        dst.write(out_json)
        dst.truncate(total)
        for no in new_dir["objects"]:
            if "offset" not in no:
                continue
            o = old_by_name[no["name"]]
            dst.seek(new_poff + no["offset"])
            if no["name"] == OBJECT:
                dst.write(payload)
                continue
            remaining, src_off, pos = o["bytes"], poff + o["offset"], 0
            while remaining > 0:
                k = min(1 << 22, remaining)
                dst.write(mm[src_off + pos: src_off + pos + k].tobytes())
                pos += k
                remaining -= k
    part_dir, p_off2 = B.parse_container(part)
    assert part.stat().st_size == total, (part.stat().st_size, total)
    pm = np.memmap(part, dtype=np.uint8, mode="r")
    names_old = [o["name"] for o in directory["objects"]]
    names_new = [o["name"] for o in part_dir["objects"]]
    assert names_old == names_new, "object list changed"
    n_same = 0
    for o_new in part_dir["objects"]:
        if "offset" not in o_new:
            continue
        align = 1 if o_new.get("kind") == "resource" else B.OBJ_ALIGN
        assert o_new["offset"] % align == 0, o_new["name"]
        o_old = old_by_name[o_new["name"]]
        if o_new["name"] == OBJECT:
            assert o_new["format"] == args.format and o_new["bytes"] == len(payload)
            if hashlib.md5(pm[p_off2 + o_new["offset"]: p_off2 + o_new["offset"] + o_new["bytes"]].tobytes()).hexdigest() != hashlib.md5(payload).hexdigest():
                raise SystemExit("BYTE PROOF FAILED: head payload in the finished file differs from what was encoded")
            continue
        for key in ("kind", "shape", "format", "layout", "bytes"):
            assert o_new.get(key) == o_old.get(key), (o_new["name"], key)
        if md5_stream(pm, p_off2 + o_new["offset"], o_new["bytes"]) != md5_stream(mm, poff + o_old["offset"], o_old["bytes"]):
            raise SystemExit("BYTE PROOF FAILED: %s differs from the base" % o_new["name"])
        n_same += 1
    del pm
    part.rename(out)
    prov = {"tool": "tools/convert/qwen3_8_27b/head_overlay_q8.py", "tool_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "base": {"path": str(base), "size": base_total}, "out": {"path": str(out), "size": total}, "q8_gguf": args.q8_gguf, "bf16_dir": args.bf16_dir,
            "head": {"old_format": head["format"], "new_format": args.format, "rows": R, "keep_rows": int(len(keep)), "rel_rms_vs_q8_source": round(rel, 5),
                     "rel_rms_vs_bf16_sample": None if rel_bf16 is None else round(rel_bf16, 5), "rel_rms_q8_reference_vs_bf16_sample": None if rel_q8_bf16 is None else round(rel_q8_bf16, 5),
                     "payload_md5": hashlib.md5(payload).hexdigest()},
            "untouched_objects_byte_equal": n_same, "seconds": round(time.time() - t0, 1)}
    with open(str(out) + (".head" if OBJECT.endswith("output_head") else ".emb") + ".provenance.json", "w") as f:
        json.dump(prov, f, indent=1)
    print("wrote %s (%.3f GB): %d untouched objects byte-equal to the base; head %s relative RMS vs Q8_0 source %.5f; %.0f s" % (out, total / 1e9, n_same, args.format, rel, time.time() - t0), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--base", required=True)
    b.add_argument("--q8-gguf", required=True)
    b.add_argument("--bf16-dir", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--format", choices=FORMATS, default="Q6G64_F16S")
    b.add_argument("--object", default=OBJECT, help="object to replace: text/output_head (default) or text/token_embedding (the INPUT table)")
    b.add_argument("--gguf-tensor", default=GGUF_HEAD, help="tensor of the Q8_0 GGUF: output.weight (default) or token_embd.weight")
    b.add_argument("--hf-tensor", default=HF_HEAD, help="tensor of the official BF16 checkpoint used for the information line: lm_head.weight (default) or the embedding name")
    b.add_argument("--threads", type=int, default=6)
    b.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    return build(a)


if __name__ == "__main__":
    sys.exit(main())
