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
HF_EMBED = "model.language_model.embed_tokens.weight"
OFFICIAL_ROWS = 248320


def _spec(name: str):
    from tools.artifact import numeric as N

    return N.QUANT_FORMATS[name]


def _source_rows(full: torch.Tensor, keep: np.ndarray, r0: int, r1: int, K: int) -> torch.Tensor:
    rows = torch.zeros((r1 - r0, K), dtype=torch.float32)
    hi = min(r1, len(keep))
    if r0 < hi:
        rows[: hi - r0] = full.index_select(0, torch.from_numpy(keep[r0:hi])).float()
    return rows


def quantize_table(full: torch.Tensor, keep: np.ndarray, R: int, K: int, spec):
    from tools.convert.qwen3_8_27b.convert_iq3 import quantize_rowsplit

    codes, scales = [], []
    for r0 in range(0, R, ROW_CHUNK):
        r1 = min(r0 + ROW_CHUNK, R)
        qt = quantize_rowsplit(_source_rows(full, keep, r0, r1, K), spec)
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
    from tools.artifact import layouts as L
    from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B
    from tools.convert.qwen3_8_27b.bf16_lineage_audit import FileView, keep_array

    torch.set_num_threads(args.threads)
    base, out = Path(args.base), Path(args.out)
    spec = _spec(args.format)
    directory, poff = B.parse_container(base)
    old_by_name = {o["name"]: o for o in directory["objects"]}
    emb = old_by_name["text/token_embedding"]
    R, K = emb["shape"]
    fv = FileView(base)
    keep = keep_array(fv, args.bf16_dir)
    assert len(keep) <= R and K == 5120, (len(keep), R, K)
    reader = B.LocalSafetensors(args.bf16_dir)
    full = reader.get(HF_EMBED)
    assert tuple(full.shape) == (OFFICIAL_ROWS, K), full.shape
    t0 = time.time()
    print("base %s: embedding %s %s rows=%d (keep-set %d rows, pad rows %d)  -> %s" % (base.name, emb["format"], emb["layout"], R, len(keep), R - len(keep), args.format), flush=True)
    codes, scales = quantize_table(full, keep, R, K, spec)
    payload = L.encode_row_split(codes, scales, spec, (R, K))
    geometry = L.row_split_geometry(spec, (R, K))
    assert len(payload) == geometry.payload_bytes
    print("quantized + encoded %d bytes (%.1f MB) in %.0f s" % (len(payload), len(payload) / 1e6, time.time() - t0), flush=True)

    se = sr = 0.0
    exact_bad = 0
    pad_nonzero = 0
    for r0, r1, dec in decode_chunks(payload, spec, R, K):
        src = _source_rows(full, keep, r0, r1, K)
        se += float(((dec.double() - src.double()) ** 2).sum())
        sr += float((src.double() ** 2).sum())
        ref = (codes[r0:r1].float() * scales[r0:r1].float().unsqueeze(-1)).reshape(r1 - r0, -1)[:, :K]
        if not torch.equal(dec, ref):
            exact_bad += 1
        if r1 > len(keep):
            pad_nonzero += int((dec[max(0, len(keep) - r0):] != 0).sum())
    rel = (se / sr) ** 0.5
    print("decode check: relative RMS vs BF16 %.5f; chunks where decode != codes*scales: %d; non-zero pad entries: %d" % (rel, exact_bad, pad_nonzero), flush=True)
    if exact_bad or pad_nonzero:
        raise SystemExit("emb_overlay_bf16: the encoded payload does not decode to its own codes (layout bug) -- abort")

    old_payload = bytes(fv.payload("text/token_embedding"))
    old_spec = _spec(emb["format"])
    rng = np.random.default_rng(7)
    sample = np.sort(rng.integers(0, len(keep), size=2048))
    old_geo = L.row_split_geometry(old_spec, (R, K))
    new_geo = geometry
    se_old = se_new = sr_s = 0.0
    for r in sample[:512]:
        src = _source_rows(full, keep, int(r), int(r) + 1, K).double()
        po = L.split_row_planes(old_payload, old_geo, int(r), 1)
        pn = L.split_row_planes(payload, new_geo, int(r), 1)
        do = L.dequantize_row_split(po, old_spec, (1, K), dtype=torch.float32).double()
        dn = L.dequantize_row_split(pn, spec, (1, K), dtype=torch.float32).double()
        se_old += float(((do - src) ** 2).sum())
        se_new += float(((dn - src) ** 2).sum())
        sr_s += float((src ** 2).sum())
    print("sampled rows (512): old %s relative RMS %.4f  ->  new %s %.4f" % (emb["format"], (se_old / sr_s) ** 0.5, args.format, (se_new / sr_s) ** 0.5), flush=True)
    if not (se_new < se_old):
        raise SystemExit("emb_overlay_bf16: the new table is not closer to BF16 than the old one -- abort")

    new_dir = copy.deepcopy(directory)
    no_by_name = {o["name"]: o for o in new_dir["objects"]}
    ne = no_by_name["text/token_embedding"]
    ne["format"] = args.format
    ne["layout"] = "row-split-k128-v1"
    ne["bytes"] = len(payload)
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
            if no["name"] == "text/token_embedding":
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
        if o_new["name"] == "text/token_embedding":
            assert o_new["format"] == args.format and o_new["bytes"] == len(payload)
            if hashlib.md5(pm[p_off2 + o_new["offset"]: p_off2 + o_new["offset"] + o_new["bytes"]].tobytes()).hexdigest() != hashlib.md5(payload).hexdigest():
                raise SystemExit("BYTE PROOF FAILED: embedding payload in the finished file differs from what was encoded")
            continue
        for key in ("kind", "shape", "format", "layout", "bytes"):
            assert o_new.get(key) == o_old.get(key), (o_new["name"], key)
        if md5_stream(pm, p_off2 + o_new["offset"], o_new["bytes"]) != md5_stream(mm, poff + o_old["offset"], o_old["bytes"]):
            raise SystemExit("BYTE PROOF FAILED: %s differs from the base" % o_new["name"])
        n_same += 1
    del pm
    part.rename(out)
    prov = {"tool": "tools/convert/qwen3_8_27b/emb_overlay_bf16.py", "tool_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "base": {"path": str(base), "size": base_total}, "out": {"path": str(out), "size": total}, "bf16_dir": args.bf16_dir,
            "source_revision": (json.loads((Path(args.bf16_dir) / "VERIFIED.json").read_text()).get("revision") if (Path(args.bf16_dir) / "VERIFIED.json").exists() else None),
            "embedding": {"old_format": emb["format"], "new_format": args.format, "rows": R, "keep_rows": int(len(keep)), "rel_rms_vs_bf16": round(rel, 5), "payload_md5": hashlib.md5(payload).hexdigest()},
            "untouched_objects_byte_equal": n_same, "seconds": round(time.time() - t0, 1)}
    with open(str(out) + ".emb.provenance.json", "w") as f:
        json.dump(prov, f, indent=1)
    print("wrote %s (%.3f GB): %d untouched objects byte-equal to the base; embedding %s relative RMS %.5f; %.0f s" % (out, total / 1e9, n_same, args.format, rel, time.time() - t0), flush=True)
    return 0


def fake_gguf(args) -> int:
    import gguf

    from tools.artifact import layouts as L
    from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B
    from tools.convert.qwen3_8_27b.bf16_lineage_audit import FileView, keep_array

    torch.set_num_threads(args.threads)
    fv = FileView(Path(args.file))
    emb = fv.objs["text/token_embedding"]
    R, K = emb["shape"]
    spec = _spec(emb["format"])
    keep = keep_array(fv, args.bf16_dir)
    payload = bytes(fv.payload("text/token_embedding"))
    table = np.zeros((OFFICIAL_ROWS, K), dtype=np.float16)
    for r0, r1, dec in decode_chunks(payload, spec, R, K):
        hi = min(r1, len(keep))
        if r0 < hi:
            table[keep[r0:hi]] = dec[: hi - r0].numpy().astype(np.float16)
    print("decoded %s table (%d kept rows) into the official %d-row space as F16" % (emb["format"], len(keep), OFFICIAL_ROWS), flush=True)
    if args.compare_gguf:
        rd = gguf.GGUFReader(args.compare_gguf, "r")
        t = next(x for x in rd.tensors if x.name == "token_embd.weight")
        ref = np.asarray(t.data).reshape(OFFICIAL_ROWS, K)
        rng = np.random.default_rng(3)
        idx = np.sort(keep[rng.integers(0, len(keep), size=4000)])
        diff = np.abs(table[idx].astype(np.float32) - ref[idx].astype(np.float32))
        print("compare with %s on 4000 kept rows: max |diff| %.3g, rows not bit-equal %d, rel-RMS(table, ref) %.3g" % (
            args.compare_gguf, float(diff.max()), int((diff.max(axis=1) > 0).sum()),
            float(np.sqrt((diff.astype(np.float64) ** 2).sum() / (ref[idx].astype(np.float64) ** 2).sum()))), flush=True)
    out = Path(args.out)
    part = Path(str(out) + ".partial")
    w = gguf.GGUFWriter(str(part), "qwen35")
    w.add_tensor("token_embd.weight", table, raw_dtype=gguf.GGMLQuantizationType.F16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    part.rename(out)
    json.dump({"tool": "tools/convert/qwen3_8_27b/emb_overlay_bf16.py fake-gguf", "file": args.file, "embedding_format": emb["format"], "payload_md5": hashlib.md5(payload).hexdigest(),
               "rows_official": OFFICIAL_ROWS, "keep_rows": int(len(keep))}, open(str(out) + ".donor.json", "w"), indent=1)
    print("wrote %s (%.2f GB)" % (out, out.stat().st_size / 1e9), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--base", required=True)
    b.add_argument("--bf16-dir", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--format", choices=FORMATS, default="Q6G64_F16S")
    b.add_argument("--threads", type=int, default=6)
    b.add_argument("--dry-run", action="store_true")
    g = sub.add_parser("fake-gguf")
    g.add_argument("--file", required=True)
    g.add_argument("--bf16-dir", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--compare-gguf")
    g.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    return build(a) if a.cmd == "build" else fake_gguf(a)


if __name__ == "__main__":
    sys.exit(main())
