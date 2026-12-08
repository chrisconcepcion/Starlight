#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from tools.artifact.layouts import dequantize_row_split, encode_row_split

ALIGN = 256
DEFAULT_BASE = "/home/alice/models/dflash2/qwen38_27b_dflash2_zlab_q4g64_pruned.sidecar.json"
DEFAULT_BF16 = "/home/alice/models/dflash2/hf_zlab_bf16"
GROUP = 64


def quant_sym2(g: torch.Tensor, iters: int, clip0: float):
    amax = g.abs().amax(dim=1, keepdim=True)
    zero = amax == 0
    s = torch.where(zero, torch.ones_like(amax), amax * (clip0 / 3.0))
    for _ in range(iters):
        q = torch.clamp(2.0 * torch.round((g / s - 1.0) * 0.5) + 1.0, -3.0, 3.0)
        num = (g * q).sum(dim=1, keepdim=True)
        den = (q * q).sum(dim=1, keepdim=True)
        s = torch.where(zero, torch.ones_like(s), num / den)
    s16 = s.to(torch.float16)
    sf = s16.to(torch.float32)
    q = torch.clamp(2.0 * torch.round((g / sf - 1.0) * 0.5) + 1.0, -3.0, 3.0)
    q = torch.where(zero, torch.zeros_like(q), q)
    return q.to(torch.int8), s16.reshape(-1)


def quantize_row_2bit(x2d: np.ndarray, iters: int, clip0: float):
    n, k = x2d.shape
    k_pad = (k + 127) // 128 * 128
    gpr = k_pad // GROUP
    x = torch.zeros((n, k_pad), dtype=torch.float32)
    x[:, :k] = torch.from_numpy(np.ascontiguousarray(x2d, dtype=np.float32))
    g = x.reshape(n * gpr, GROUP)
    q, s16 = quant_sym2(g, iters, clip0)
    deq = q.to(torch.float32) * s16.to(torch.float32)[:, None]
    err = torch.linalg.vector_norm(deq - g).item()
    ref = torch.linalg.vector_norm(g).item()
    return q.reshape(n, gpr, GROUP), s16.reshape(n, gpr), (err / ref if ref else 0.0)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sidecar(json_path):
    man = json.load(open(json_path))
    binp = Path(json_path).with_suffix(".bin")
    return man, binp


def build_name_map():
    from tools.convert.qwen3_8_27b.dflash2.emit_sidecar_from_recipe import build_name_map as bnm
    return {v: k for k, v in bnm().items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_prefix", nargs="?")
    ap.add_argument("--rows", default=None)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--kept-from", default=None)
    ap.add_argument("--bf16", default=DEFAULT_BF16)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--clip0", type=float, default=0.65)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.out_prefix or not a.rows:
        ap.error("need OUT_PREFIX and --rows")

    from tools.convert.common.safetensors import ShardReader
    base_man, base_bin = load_sidecar(a.base)
    base_blob = np.memmap(base_bin, dtype=np.uint8, mode="r")
    kept_man = kept_blob = None
    if a.kept_from:
        kept_man, kept_bin = load_sidecar(a.kept_from)
        kept_blob = np.memmap(kept_bin, dtype=np.uint8, mode="r")
        kept_rows = {r["name"]: r for r in kept_man["tensors"]}
    reader = ShardReader.from_file(Path(a.bf16) / "model.safetensors")
    src_of = build_name_map()
    pat = None if a.rows == "all" else re.compile(a.rows)

    out_rows, blob, rel = [], bytearray(), {}
    for r in base_man["tensors"]:
        name = r["name"]
        selected = (r["encoding"] == "q4g64_f16s") and (pat is None or pat.search(name))
        row = dict(r)
        if selected:
            x = reader.get(src_of[name]).to(torch.float32).cpu().numpy()
            n, k = int(x.shape[0]), int(x.shape[1])
            assert r["shape"] == [n, k], (name, r["shape"], x.shape)
            codes, scales, rr = quantize_row_2bit(x, a.iters, a.clip0)
            payload = encode_row_split(codes, scales, "Q4G64_F16S", (n, k))
            rel[name] = rr
            row.update({"encoding": "q4g64_f16s", "bytes": len(payload)})
            print(f"  2bit {name:34s} [{n},{k}] relRMS {rr:.4f}", flush=True)
        else:
            src_row, src_blob = r, base_blob
            if kept_man is not None and r["encoding"] == "q4g64_f16s":
                src_row, src_blob = kept_rows[name], kept_blob
            payload = bytes(src_blob[src_row["offset"]: src_row["offset"] + src_row["bytes"]])
            row = dict(src_row)
        off = (len(blob) + ALIGN - 1) // ALIGN * ALIGN
        blob.extend(b"\x00" * (off - len(blob)))
        blob.extend(payload)
        row["offset"] = off
        row["bytes"] = len(payload)
        out_rows.append(row)

    man = dict(base_man)
    if kept_man is not None:
        for key in kept_man:
            if key.startswith("provenance"):
                man[key] = kept_man[key]
    man["tensors"] = out_rows
    man["provenance_lowbit_emulation"] = {
        "purpose": "numerics emulation of a 2-bit drafter: 2-bit symmetric grid {-3,-1,1,3}*s_f16 per 64 along K stored in q4g64_f16s rows (bytes unchanged)",
        "NOT_A_SIZE_ARTIFACT": True,
        "grid": "sym2", "iters": a.iters, "clip0": a.clip0, "group": GROUP,
        "rows_selected": sorted(rel), "rel_rms": rel,
        "base": a.base, "base_sha256_json": sha256_file(a.base),
        "kept_from": a.kept_from, "bf16_source": str(Path(a.bf16) / "model.safetensors"),
    }
    Path(a.out_prefix + ".sidecar.json").write_text(json.dumps(man, indent=1))
    Path(a.out_prefix + ".sidecar.bin").write_bytes(bytes(blob))
    tot = sum(rr["bytes"] for rr in out_rows)
    print(f"{len(out_rows)} tensors, {tot:,} B payload, {len(rel)} rows at the 2-bit grid -> {a.out_prefix}.sidecar.[json|bin]")
    if rel:
        w = [rr for rr in rel.values()]
        print(f"  relRMS over selected rows: min {min(w):.4f} mean {sum(w) / len(w):.4f} max {max(w):.4f}")
    return 0


def selftest():
    torch.manual_seed(7)
    x = torch.randn(4096, GROUP)
    q, s = quant_sym2(x, 8, 0.65)
    assert set(torch.unique(q).tolist()) <= {-3, -1, 1, 3}, torch.unique(q)
    deq = q.float() * s.float()[:, None]
    rel_opt = (torch.linalg.vector_norm(deq - x) / torch.linalg.vector_norm(x)).item()
    q0, s0 = quant_sym2(x, 0, 1.0)
    deq0 = q0.float() * s0.float()[:, None]
    rel_abs = (torch.linalg.vector_norm(deq0 - x) / torch.linalg.vector_norm(x)).item()
    assert rel_opt < rel_abs, (rel_opt, rel_abs)
    assert 0.30 < rel_opt < 0.40, rel_opt
    z = torch.zeros(3, GROUP)
    qz, sz = quant_sym2(z, 4, 0.65)
    assert int(qz.abs().sum()) == 0 and torch.all(sz.float() == 1.0)
    w = np.random.RandomState(3).randn(128, 256).astype(np.float32) * 0.02
    codes, scales, rr = quantize_row_2bit(w, 8, 0.65)
    payload = encode_row_split(codes, scales, "Q4G64_F16S", (128, 256))
    back = dequantize_row_split(torch.frombuffer(bytearray(payload), dtype=torch.uint8), "Q4G64_F16S", (128, 256), dtype=torch.float32)
    want = (codes.to(torch.float32) * scales.to(torch.float32)[:, :, None]).reshape(128, 256)
    assert torch.equal(back.to(torch.float32).reshape(128, 256), want), "Q4G64 container dequant != the 2-bit grid"
    assert set(torch.unique(codes).tolist()) <= {-3, -1, 1, 3}
    print(f"emit_lowbit_emulation selftest: PASS (grid {{-3,-1,1,3}}, relRMS refined {rel_opt:.3f} < absmax {rel_abs:.3f}, zero-group codes, container roundtrip exact)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
