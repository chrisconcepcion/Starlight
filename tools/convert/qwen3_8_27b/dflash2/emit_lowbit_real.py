#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from tools.artifact.layouts import (
    decode_row_split_codes,
    dequantize_row_split,
    encode_row_split,
    row_split_geometry,
)
from tools.artifact.numeric import get_format

ALIGN = 256
GROUP = 64
DEFAULT_BASE = "/home/alice/models/dflash2/qwen38_27b_dflash2_zlab_q4g64_pruned.sidecar.json"
DEFAULT_BF16 = "/home/alice/models/dflash2/hf_zlab_bf16"
LOWBIT = {3: ("Q3G64_F16S", "q3g64_f16s"), 2: ("Q2G64_F16S", "q2g64_f16s")}
ENC_TO_BITS = {v[1]: b for b, v in LOWBIT.items()}
Q4 = ("Q4G64_F16S", "q4g64_f16s")
DEFAULT_CLIPS = (0.55, 0.7, 0.85, 1.0)
CHUNK_GROUPS = 131072


def grid_of(bits: int) -> tuple[int, int]:
    spec = get_format(LOWBIT[bits][0])
    return int(spec.qmin), int(spec.qmax)


def quant_mse(g: torch.Tensor, qmin: int, qmax: int, iters: int, clips=DEFAULT_CLIPS):
    n = g.shape[0]
    idx = g.abs().argmax(dim=1, keepdim=True)
    ext = g.gather(1, idx)
    zero = ext == 0
    best_err = torch.full((n, 1), float("inf"), dtype=torch.float32)
    best_s = torch.ones((n, 1), dtype=torch.float32)
    best_q = torch.zeros((n, g.shape[1]), dtype=torch.int8)
    for clip in clips:
        for sign in (1.0, -1.0):
            s = ext * (sign * clip / float(qmin))
            s = torch.where(zero, torch.ones_like(s), s)
            for _ in range(iters):
                q = torch.clamp(torch.round(g / s), qmin, qmax)
                num = (g * q).sum(dim=1, keepdim=True)
                den = (q * q).sum(dim=1, keepdim=True)
                s = torch.where((den > 0) & ~zero, num / den.clamp_min(1.0), s)
            s16 = s.to(torch.float16).to(torch.float32)
            s16 = torch.where(s16 == 0, torch.ones_like(s16), s16)
            q = torch.clamp(torch.round(g / s16), qmin, qmax)
            err = ((q * s16 - g) ** 2).sum(dim=1, keepdim=True)
            upd = err < best_err
            best_err = torch.where(upd, err, best_err)
            best_s = torch.where(upd, s16, best_s)
            best_q = torch.where(upd, q.to(torch.int8), best_q)
    best_q = torch.where(zero, torch.zeros_like(best_q), best_q)
    best_s = torch.where(zero, torch.ones_like(best_s), best_s)
    return best_q, best_s.reshape(-1).to(torch.float16)


def quant_absmax(g: torch.Tensor, qmin: int, qmax: int):
    scale = g.abs().amax(dim=1, keepdim=True) / float(qmax)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(g / scale), qmin, qmax)
    return q.to(torch.int8), scale.reshape(-1).to(torch.float16)


def pad_groups(x2d: np.ndarray) -> tuple[torch.Tensor, int, int, int]:
    n, k = x2d.shape
    k_pad = (k + 127) // 128 * 128
    gpr = k_pad // GROUP
    x = torch.zeros((n, k_pad), dtype=torch.float32)
    x[:, :k] = torch.from_numpy(np.ascontiguousarray(x2d, dtype=np.float32))
    return x.reshape(n * gpr, GROUP), n, k, gpr


def quantize_matrix(x2d: np.ndarray, bits: int, iters: int, clips=DEFAULT_CLIPS):
    qmin, qmax = grid_of(bits)
    g, n, k, gpr = pad_groups(x2d)
    ng = g.shape[0]
    codes = torch.empty((ng, GROUP), dtype=torch.int8)
    scales = torch.empty((ng,), dtype=torch.float16)
    err2 = err2_abs = 0.0
    ref2 = 0.0
    neg_scales = 0
    hist = torch.zeros(qmax - qmin + 1, dtype=torch.int64)
    for b in range(0, ng, CHUNK_GROUPS):
        gc = g[b:b + CHUNK_GROUPS]
        q, s = quant_mse(gc, qmin, qmax, iters, clips)
        codes[b:b + CHUNK_GROUPS] = q
        scales[b:b + CHUNK_GROUPS] = s
        deq = q.to(torch.float32) * s.to(torch.float32)[:, None]
        err2 += float(((deq - gc).double() ** 2).sum())
        ref2 += float((gc.double() ** 2).sum())
        qa, sa = quant_absmax(gc, qmin, qmax)
        dqa = qa.to(torch.float32) * sa.to(torch.float32)[:, None]
        err2_abs += float(((dqa - gc).double() ** 2).sum())
        neg_scales += int((s < 0).sum())
        hist += torch.bincount((q.to(torch.int64) - qmin).reshape(-1), minlength=qmax - qmin + 1)
    stats = {
        "rel_rms": (err2 / ref2) ** 0.5 if ref2 else 0.0,
        "rel_rms_absmax_rtn": (err2_abs / ref2) ** 0.5 if ref2 else 0.0,
        "negative_scale_fraction": neg_scales / ng,
        "code_histogram": {str(qmin + i): int(hist[i]) for i in range(hist.numel())},
    }
    return codes.reshape(n, gpr, GROUP), scales.reshape(n, gpr), stats


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sidecar(json_path):
    man = json.load(open(json_path))
    binp = Path(json_path).with_suffix(".bin")
    return man, np.memmap(binp, dtype=np.uint8, mode="r")


def row_bytes(blob, row) -> bytes:
    return bytes(blob[row["offset"]: row["offset"] + row["bytes"]])


def build_name_map() -> dict[str, str]:
    from tools.convert.qwen3_8_27b.dflash2.emit_sidecar_from_recipe import build_name_map as bnm
    return {v: k for k, v in bnm().items()}


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=False).stdout.strip()
    here = Path(__file__).resolve().relative_to(REPO)
    return {"commit": run("rev-parse", "HEAD"), "tool": str(here), "tool_dirty": bool(run("status", "--porcelain", "--", str(here)))}


def check_disk(path: Path, need: int):
    free = shutil.disk_usage(path).free
    if free < need:
        raise SystemExit(f"refusing: {path} has {free / 2**30:.2f} GiB free, need >= {need / 2**30:.2f} GiB (2x payload + margin)")


def payload_for(codes, scales, fmt_name, shape) -> bytes:
    return encode_row_split(codes, scales, fmt_name, shape)


def write_sidecar(out_prefix: str, man: dict, blob: bytearray):
    jp, bp = Path(out_prefix + ".sidecar.json"), Path(out_prefix + ".sidecar.bin")
    jt, bt = Path(str(jp) + ".partial"), Path(str(bp) + ".partial")
    bt.write_bytes(bytes(blob))
    jt.write_text(json.dumps(man, indent=1))
    os.replace(bt, bp)
    os.replace(jt, jp)


def append_row(blob: bytearray, row: dict, payload: bytes) -> dict:
    off = (len(blob) + ALIGN - 1) // ALIGN * ALIGN
    blob.extend(b"\x00" * (off - len(blob)))
    blob.extend(payload)
    row = dict(row)
    row["offset"] = off
    row["bytes"] = len(payload)
    return row


def census_lines(man: dict) -> list[str]:
    by: dict[str, list] = {}
    for r in man["tensors"]:
        by.setdefault(r["encoding"], []).append(r)
    out = []
    tot = 0
    for enc in sorted(by):
        b = sum(r["bytes"] for r in by[enc])
        tot += b
        out.append(f"  {enc:12s} {len(by[enc]):3d} rows {b / 2**20:10.1f} MiB")
    out.append(f"  {'TOTAL':12s} {len(man['tensors']):3d} rows {tot / 2**20:10.1f} MiB ({tot:,} B payload)")
    return out


def cmd_bake(a) -> int:
    from tools.convert.common.safetensors import ShardReader
    if a.threads:
        torch.set_num_threads(a.threads)
    try:
        os.nice(10)
    except OSError:
        pass
    fmt_name, enc = LOWBIT[a.bits]
    clips = tuple(float(c) for c in a.clips.split(","))
    base_man, base_blob = load_sidecar(a.base)
    base_json_sha, base_bin_sha = sha256_file(a.base), None
    pat = None if a.rows == "all" else re.compile(a.rows)
    out_dir = Path(a.out_prefix).parent
    base_bytes = sum(r["bytes"] for r in base_man["tensors"])
    check_disk(out_dir, 2 * base_bytes + (1 << 30))
    reader = ShardReader.from_file(Path(a.bf16) / "model.safetensors")
    src_of = build_name_map()

    out_rows, blob = [], bytearray()
    rel, rel_abs, rel_q4, negfrac, hists = {}, {}, {}, {}, {}
    kept_bad = []
    t_all = time.time()
    for r in base_man["tensors"]:
        name = r["name"]
        selected = r["encoding"] == Q4[1] and (pat is None or pat.search(name))
        if not selected:
            payload = row_bytes(base_blob, r)
            out_rows.append(append_row(blob, r, payload))
            continue
        t0 = time.time()
        x = reader.get(src_of[name]).to(torch.float32).cpu().numpy()
        n, k = int(x.shape[0]), int(x.shape[1])
        assert r["shape"] == [n, k], (name, r["shape"], x.shape)
        codes, scales, st = quantize_matrix(x, a.bits, a.iters, clips)
        payload = payload_for(codes, scales, fmt_name, (n, k))
        want = row_split_geometry(fmt_name, (n, k)).payload_bytes
        assert len(payload) == want, (name, len(payload), want)
        deq4 = dequantize_row_split(torch.frombuffer(bytearray(row_bytes(base_blob, r)), dtype=torch.uint8), Q4[0], (n, k), dtype=torch.float32)
        xt = torch.from_numpy(x)
        st["rel_rms_q4_incumbent"] = float(torch.linalg.vector_norm((deq4 - xt).double()) / torch.linalg.vector_norm(xt.double()))
        row = dict(r)
        row["encoding"] = enc
        out_rows.append(append_row(blob, row, payload))
        rel[name], rel_abs[name], rel_q4[name] = st["rel_rms"], st["rel_rms_absmax_rtn"], st["rel_rms_q4_incumbent"]
        negfrac[name], hists[name] = st["negative_scale_fraction"], st["code_histogram"]
        print(f"  {enc} {name:34s} [{n},{k}] relRMS {st['rel_rms']:.4f} (absmax-rtn {st['rel_rms_absmax_rtn']:.4f}, Q4 incumbent "
              f"{st['rel_rms_q4_incumbent']:.4f}) neg-scale {st['negative_scale_fraction']:.3f}  {len(payload) / 2**20:7.2f} MiB  {time.time() - t0:5.1f}s",
              flush=True)
    out_view = np.frombuffer(blob, dtype=np.uint8)
    for r_new, r_old in zip(out_rows, base_man["tensors"]):
        if r_old["encoding"] != Q4[1] or r_new["encoding"] == Q4[1]:
            if row_bytes(out_view, r_new) != row_bytes(base_blob, r_old):
                kept_bad.append(r_old["name"])
    del out_view
    if kept_bad:
        raise SystemExit(f"kept rows not byte-identical to the base: {kept_bad}")

    man = dict(base_man)
    man["tensors"] = out_rows
    man["provenance_lowbit_real"] = {
        "purpose": f"real {a.bits}-bit DFlash2 drafter: {fmt_name} rows (row-split-k128-v1) for every row the base stores as q4g64_f16s",
        "format": fmt_name, "encoding": enc, "grid": list(grid_of(a.bits)), "group": GROUP, "layout": "row-split-k128-v1",
        "scale_rule": "per-group MSE-optimal SIGNED f16 scale over the fixed integer grid (alternating minimisation, best of clips x sign inits)",
        "iters": a.iters, "clips": list(clips),
        "rows_requantized": sorted(rel), "rel_rms": rel, "rel_rms_absmax_rtn": rel_abs, "rel_rms_q4_incumbent": rel_q4,
        "negative_scale_fraction": negfrac, "code_histogram": hists,
        "kept_rows_byte_identical_to_base": True,
        "base": a.base, "base_sha256_json": base_json_sha,
        "bf16_source": str(Path(a.bf16) / "model.safetensors"),
        "bf16_source_sha256": base_man.get("source_safetensors", {}).get("sha256"),
        "tool": git_state(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_sidecar(a.out_prefix, man, blob)
    print(f"{len(out_rows)} tensors, {sum(r['bytes'] for r in out_rows):,} B payload -> {a.out_prefix}.sidecar.[json|bin]  ({time.time() - t_all:.0f}s)")
    for line in census_lines(man):
        print(line)
    w = list(rel.values())
    if w:
        print(f"  relRMS over {len(w)} requantized rows: min {min(w):.4f} mean {sum(w) / len(w):.4f} max {max(w):.4f}  "
              f"(Q4 incumbent mean {sum(rel_q4.values()) / len(w):.4f}, absmax-rtn at this width mean {sum(rel_abs.values()) / len(w):.4f})")
    return 0


def cmd_verify(a) -> int:
    from tools.convert.common.safetensors import ShardReader
    man, blob = load_sidecar(a.prefix + ".sidecar.json")
    prov = man.get("provenance_lowbit_real")
    if prov is None:
        raise SystemExit("not a real low-bit sidecar (no provenance_lowbit_real)")
    base_man, base_blob = load_sidecar(prov["base"])
    base_rows = {r["name"]: r for r in base_man["tensors"]}
    src_of = build_name_map()
    reader = ShardReader.from_file(Path(a.bf16) / "model.safetensors")
    bad: list[str] = []
    prev_end = 0
    seen = 0
    sample = set(sorted(prov["rows_requantized"])[:: max(1, len(prov["rows_requantized"]) // a.sample)]) if a.sample else set(prov["rows_requantized"])
    for r in man["tensors"]:
        if r["offset"] % ALIGN != 0 or r["offset"] < prev_end:
            bad.append(f"{r['name']}: offset {r['offset']} misaligned/overlapping (prev end {prev_end})")
        prev_end = r["offset"] + r["bytes"]
        if r["offset"] + r["bytes"] > len(blob):
            bad.append(f"{r['name']}: runs past EOF")
            continue
        if r["encoding"] in ENC_TO_BITS:
            bits = ENC_TO_BITS[r["encoding"]]
            fmt_name = LOWBIT[bits][0]
            n, k = r["shape"]
            want = row_split_geometry(fmt_name, (n, k)).payload_bytes
            if r["bytes"] != want:
                bad.append(f"{r['name']}: {r['bytes']} B != geometry model {want} B")
            if r["name"] in sample:
                seen += 1
                x = reader.get(src_of[r["name"]]).to(torch.float32)
                deq = dequantize_row_split(torch.frombuffer(bytearray(row_bytes(blob, r)), dtype=torch.uint8), fmt_name, (n, k), dtype=torch.float32)
                rr = float(torch.linalg.vector_norm((deq - x).double()) / torch.linalg.vector_norm(x.double()))
                qmin, qmax = grid_of(bits)
                scales, codes = decode_row_split_codes(torch.frombuffer(bytearray(row_bytes(blob, r)), dtype=torch.uint8), fmt_name, (n, k))
                if int(codes.min()) < qmin or int(codes.max()) > qmax:
                    bad.append(f"{r['name']}: code outside [{qmin},{qmax}]")
                if abs(rr - prov["rel_rms"][r["name"]]) > 1e-6:
                    bad.append(f"{r['name']}: recomputed relRMS {rr:.6f} != recorded {prov['rel_rms'][r['name']]:.6f}")
                if not bool(torch.isfinite(scales.float()).all()) or bool((scales == 0).any()):
                    bad.append(f"{r['name']}: non-finite or zero scale")
        else:
            br = base_rows[r["name"]]
            if row_bytes(blob, r) != row_bytes(base_blob, br):
                bad.append(f"{r['name']}: kept row differs from the base")
    if prev_end > len(blob):
        bad.append("file shorter than manifest")
    for line in census_lines(man):
        print(line)
    if bad:
        print("VERIFY: FAIL")
        for b in bad:
            print("  ", b)
        return 1
    print(f"VERIFY: PASS ({seen} low-bit rows re-decoded against the BF16 source, every kept row byte-identical to the base, offsets aligned, sizes = geometry model)")
    return 0


def cmd_expand(a) -> int:
    real_man, real_blob = load_sidecar(a.real_prefix + ".sidecar.json")
    base_man, base_blob = load_sidecar(a.base)
    base_rows = {r["name"]: r for r in base_man["tensors"]}
    pat = None if a.rows == "all" else re.compile(a.rows)
    out_dir = Path(a.out_prefix).parent
    check_disk(out_dir, 2 * sum(r["bytes"] for r in base_man["tensors"]) + (1 << 30))
    out_rows, blob, expanded = [], bytearray(), []
    for r in real_man["tensors"]:
        name = r["name"]
        if r["encoding"] in ENC_TO_BITS and (pat is None or pat.search(name)):
            bits = ENC_TO_BITS[r["encoding"]]
            n, k = r["shape"]
            scales, codes = decode_row_split_codes(torch.frombuffer(bytearray(row_bytes(real_blob, r)), dtype=torch.uint8), LOWBIT[bits][0], (n, k))
            payload = encode_row_split(codes.contiguous(), scales.contiguous(), Q4[0], (n, k))
            row = dict(r)
            row["encoding"] = Q4[1]
            out_rows.append(append_row(blob, row, payload))
            expanded.append(name)
        elif r["encoding"] in ENC_TO_BITS:
            br = base_rows[name]
            out_rows.append(append_row(blob, br, row_bytes(base_blob, br)))
        else:
            out_rows.append(append_row(blob, r, row_bytes(real_blob, r)))
    man = dict(real_man)
    man["tensors"] = out_rows
    man.pop("provenance_lowbit_real", None)
    man["provenance_lowbit_emulation"] = {
        "purpose": "numerics emulation of a REAL low-bit drafter: the real Q3G64/Q2G64 codes+scales stored in q4g64_f16s rows (bytes = the Q4 container's)",
        "NOT_A_SIZE_ARTIFACT": True, "grid_source": "real", "rows_selected": sorted(expanded), "rows_selected_regex": a.rows,
        "real_sidecar": a.real_prefix + ".sidecar.json", "real_sidecar_sha256_json": sha256_file(a.real_prefix + ".sidecar.json"),
        "real_provenance": real_man.get("provenance_lowbit_real"),
        "base": a.base, "tool": git_state(),
    }
    write_sidecar(a.out_prefix, man, blob)
    print(f"{len(out_rows)} tensors, {sum(r['bytes'] for r in out_rows):,} B payload, {len(expanded)} rows at the real low-bit grid -> {a.out_prefix}.sidecar.[json|bin]")
    return 0


def cmd_census(a) -> int:
    man, _ = load_sidecar(a.prefix + ".sidecar.json")
    for line in census_lines(man):
        print(line)
    if a.base:
        bman, _ = load_sidecar(a.base)
        d = sum(r["bytes"] for r in man["tensors"]) - sum(r["bytes"] for r in bman["tensors"])
        print(f"  delta vs base: {d / 2**20:+.1f} MiB = {-d / 17408:+,.0f} KV tokens at 17,408 B/token (DFlash2/plain int4-group64 KV)")
    return 0


def selftest() -> int:
    torch.manual_seed(11)
    for bits in (3, 2):
        qmin, qmax = grid_of(bits)
        fmt_name = LOWBIT[bits][0]
        x = torch.randn(8192, GROUP)
        q, s = quant_mse(x, qmin, qmax, 6)
        assert int(q.min()) >= qmin and int(q.max()) <= qmax, (bits, int(q.min()), int(q.max()))
        deq = q.float() * s.float()[:, None]
        e_mse = float(torch.linalg.vector_norm(deq - x) / torch.linalg.vector_norm(x))
        qa, sa = quant_absmax(x, qmin, qmax)
        e_abs = float(torch.linalg.vector_norm(qa.float() * sa.float()[:, None] - x) / torch.linalg.vector_norm(x))
        assert e_mse < e_abs, (bits, e_mse, e_abs)
        lo, hi = (0.10, 0.30) if bits == 3 else (0.30, 0.45)
        assert lo < e_mse < hi, (bits, e_mse)
        assert int((s < 0).sum()) > 0.25 * s.numel() and int((s > 0).sum()) > 0.25 * s.numel(), (bits, int((s < 0).sum()), s.numel())
        w = (torch.randn(128, 256) * 0.02).numpy()
        codes, scales, st = quantize_matrix(w, bits, 6)
        payload = encode_row_split(codes, scales, fmt_name, (128, 256))
        assert len(payload) == row_split_geometry(fmt_name, (128, 256)).payload_bytes
        per_group = {3: 24 + 2, 2: 16 + 2}[bits]
        assert row_split_geometry(fmt_name, (128, 256)).scale_offset >= 128 * 4 * (per_group - 2), "code plane too small"
        back = dequantize_row_split(torch.frombuffer(bytearray(payload), dtype=torch.uint8), fmt_name, (128, 256), dtype=torch.float32)
        want = (codes.float() * scales.float()[:, :, None]).reshape(128, 256)
        assert torch.equal(back, want), f"{fmt_name} container dequant != codes*scales"
        assert abs(st["rel_rms"] - float(torch.linalg.vector_norm(back - torch.from_numpy(w)) / torch.linalg.vector_norm(torch.from_numpy(w)))) < 1e-6
        sc2, cd2 = decode_row_split_codes(torch.frombuffer(bytearray(payload), dtype=torch.uint8), fmt_name, (128, 256))
        p4 = encode_row_split(cd2.contiguous(), sc2.contiguous(), Q4[0], (128, 256))
        back4 = dequantize_row_split(torch.frombuffer(bytearray(p4), dtype=torch.uint8), Q4[0], (128, 256), dtype=torch.float32)
        assert torch.equal(back4, back), f"{fmt_name} -> Q4 container expansion changed the values"
        z = torch.zeros(5, GROUP)
        qz, sz = quant_mse(z, qmin, qmax, 4)
        assert int(qz.abs().sum()) == 0 and bool((sz.float() == 1.0).all())
        assert len(payload) < len(p4)
        print(f"  {fmt_name}: relRMS MSE-rule {e_mse:.3f} < absmax-rtn {e_abs:.3f}; signed scales used; container roundtrip + Q4 expansion exact; "
              f"{len(payload)} B vs Q4 {len(p4)} B ({len(payload) / len(p4):.3f})")
    g = torch.zeros(1, GROUP)
    g[0, :4] = torch.tensor([1.0, 1.0, 0.5, 0.5])
    g[0, 4:] = torch.randn(GROUP - 4) * 0.01
    q2, s2 = quant_mse(g, -2, 1, 6)
    qa2, sa2 = quant_absmax(g, -2, 1)
    e2 = float(((q2.float() * s2.float()[:, None] - g) ** 2).sum())
    ea2 = float(((qa2.float() * sa2.float()[:, None] - g) ** 2).sum())
    assert e2 < 0.1 * ea2 and float(s2) < 0, (e2, ea2, float(s2))
    print("emit_lowbit_real selftest: PASS (Q3 [-4,3] and Q2 [-2,1]: grid membership, MSE-optimal signed scale beats absmax-RTN, container roundtrip exact, "
          "Q4 expansion exact, geometry sizes, zero groups, positive-tail orientation)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("bake")
    b.add_argument("out_prefix")
    b.add_argument("--bits", type=int, choices=sorted(LOWBIT), required=True)
    b.add_argument("--base", default=DEFAULT_BASE)
    b.add_argument("--bf16", default=DEFAULT_BF16)
    b.add_argument("--rows", default="all")
    b.add_argument("--iters", type=int, default=6)
    b.add_argument("--clips", default=",".join(str(c) for c in DEFAULT_CLIPS))
    b.add_argument("--threads", type=int, default=6)
    v = sub.add_parser("verify")
    v.add_argument("prefix")
    v.add_argument("--bf16", default=DEFAULT_BF16)
    v.add_argument("--sample", type=int, default=0, help="re-decode only ~N evenly spaced low-bit rows (0 = all)")
    e = sub.add_parser("expand")
    e.add_argument("real_prefix")
    e.add_argument("out_prefix")
    e.add_argument("--rows", default="all")
    e.add_argument("--base", default=DEFAULT_BASE)
    c = sub.add_parser("census")
    c.add_argument("prefix")
    c.add_argument("--base", default=None)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.cmd == "bake":
        return cmd_bake(a)
    if a.cmd == "verify":
        return cmd_verify(a)
    if a.cmd == "expand":
        return cmd_expand(a)
    if a.cmd == "census":
        return cmd_census(a)
    ap.error("need a subcommand or --selftest")
    return 2


if __name__ == "__main__":
    sys.exit(main())
