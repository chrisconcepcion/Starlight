#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
LLAMA = os.environ.get("KLD27_LLAMA_TREE", "/home/alice/wt-llama-dflash2")
sys.path.insert(0, os.path.join(LLAMA, "gguf-py"))
LIB = os.environ.get("KLD27_GGML_BASE", os.path.join(LLAMA, "build-hip", "bin", "libggml-base.so"))

from tools.convert.qwen3_8_27b.dflash2 import emit_lowbit_real as L
from tools.convert.qwen3_8_27b.dflash2.emit_sidecar import encode_rowsplit

GGML = {"iq4_xs": "IQ4_XS", "iq3_s": "IQ3_S", "iq3_xxs": "IQ3_XXS", "iq4_nl": "IQ4_NL", "q4_k": "Q4_K", "q3_k": "Q3_K"}
BLOCK = {"iq4_xs": 256, "iq3_s": 256, "iq3_xxs": 256, "iq4_nl": 32, "q4_k": 256, "q3_k": 256}
BPW = {"iq4_xs": 4.25, "iq3_s": 3.4375, "iq3_xxs": 3.0625, "iq4_nl": 4.5, "q4_k": 4.5, "q3_k": 3.4375, "q4mse": 4.25, "w8": 8.5}
W8 = ("W8G32_F16S", "w8g32_f16s", 8, 32)
IQ_MAX_K = 17408
REAL_BLOCK = 256
REAL_BLOCK_BYTES = {"iq4_xs": 136, "iq3_s": 110, "iq3_xxs": 98}


class Traits(ctypes.Structure):
    _fields_ = [("type_name", ctypes.c_char_p), ("blck_size", ctypes.c_int64), ("blck_size_interleave", ctypes.c_int64), ("type_size", ctypes.c_size_t),
                ("is_quantized", ctypes.c_bool), ("to_float", ctypes.c_void_p), ("from_float_ref", ctypes.c_void_p)]


def ggml_lib():
    lib = ctypes.CDLL(LIB)
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.ggml_get_type_traits.restype = ctypes.POINTER(Traits)
    lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
    return lib


def ggml_roundtrip(lib, gtype: int, x: np.ndarray, pool: ThreadPoolExecutor) -> np.ndarray:
    return ggml_quantize_rows(lib, gtype, x, pool)[1]


def ggml_quantize_rows(lib, gtype: int, x: np.ndarray, pool: ThreadPoolExecutor) -> tuple[np.ndarray, np.ndarray]:
    lib.ggml_quantize_init(gtype)
    tr = lib.ggml_get_type_traits(gtype).contents
    to_float = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(tr.to_float)
    rows, k = x.shape
    x = np.ascontiguousarray(x, dtype=np.float32)
    row_bytes = k // tr.blck_size * tr.type_size
    q = np.empty((rows, row_bytes), dtype=np.uint8)
    y = np.empty((rows, k), dtype=np.float32)
    step = 64

    def job(r0):
        r1 = min(rows, r0 + step)
        n = lib.ggml_quantize_chunk(gtype, x[r0:r1].ctypes.data, q[r0:r1].ctypes.data, 0, r1 - r0, k, None)
        if n != (r1 - r0) * row_bytes:
            raise RuntimeError("quantize wrote %d, expected %d" % (n, (r1 - r0) * row_bytes))
        for r in range(r0, r1):
            to_float(q[r].ctypes.data, y[r].ctypes.data, k)

    list(pool.map(job, range(0, rows, step)))
    return q, y


def q4_mse_payload(x: np.ndarray, iters: int = 6) -> tuple[bytes, float]:
    n, k = x.shape
    g, _, _, gpr = L.pad_groups(x)
    ng = g.shape[0]
    codes = torch.empty((ng, L.GROUP), dtype=torch.int8)
    scales = torch.empty((ng,), dtype=torch.float16)
    err2 = ref2 = 0.0
    for b in range(0, ng, L.CHUNK_GROUPS):
        gc = g[b:b + L.CHUNK_GROUPS]
        q, s = L.quant_mse(gc, -8, 7, iters, L.DEFAULT_CLIPS)
        codes[b:b + L.CHUNK_GROUPS] = q
        scales[b:b + L.CHUNK_GROUPS] = s
        deq = q.to(torch.float32) * s.to(torch.float32)[:, None]
        err2 += float(((deq - gc).double() ** 2).sum())
        ref2 += float((gc.double() ** 2).sum())
    payload = L.payload_for(codes.reshape(n, gpr, L.GROUP), scales.reshape(n, gpr), L.Q4[0], (n, k))
    return payload, (err2 / ref2) ** 0.5 if ref2 else 0.0


def cmd_bake(a) -> int:
    from tools.convert.common.safetensors import ShardReader
    if a.threads:
        torch.set_num_threads(a.threads)
    try:
        os.nice(10)
    except OSError:
        pass
    fmt = a.format
    if fmt not in GGML and fmt not in ("q4mse", "w8"):
        raise SystemExit("unknown --format %s" % fmt)
    if a.real and fmt not in REAL_BLOCK_BYTES:
        raise SystemExit("--real carries iq4_xs, iq3_s or iq3_xxs only")
    base_man, base_blob = L.load_sidecar(a.base)
    pat = None if a.rows == "all" else re.compile(a.rows)
    out_dir = Path(a.out_prefix).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    base_bytes = sum(r["bytes"] for r in base_man["tensors"])
    L.check_disk(out_dir, 2 * base_bytes + (1 << 30))
    reader = ShardReader.from_file(Path(a.bf16) / "model.safetensors")
    src_of = L.build_name_map()
    lib = ggml_lib() if fmt in GGML else None
    pool = ThreadPoolExecutor(max_workers=max(1, a.threads))

    out_rows, blob = [], bytearray()
    rel, rel_final, rel_q4 = {}, {}, {}
    t_all = time.time()
    first_check = True
    for r in base_man["tensors"]:
        name = r["name"]
        selected = r["encoding"] == L.Q4[1] and (pat is None or pat.search(name))
        if selected and a.real and int(r["shape"][1]) > IQ_MAX_K:
            print(f"  keep       {name:34s} K={r['shape'][1]} > {IQ_MAX_K}: stays {L.Q4[1]} (IQ activation scratch)", flush=True)
            selected = False
        if not selected:
            out_rows.append(L.append_row(blob, r, L.row_bytes(base_blob, r)))
            continue
        t0 = time.time()
        x = reader.get(src_of[name]).to(torch.float32).cpu().numpy()
        n, k = int(x.shape[0]), int(x.shape[1])
        assert r["shape"] == [n, k], (name, r["shape"], x.shape)
        row = dict(r)
        y = None
        if fmt in GGML:
            if k % BLOCK[fmt]:
                raise SystemExit("%s: K=%d not a multiple of %d for %s" % (name, k, BLOCK[fmt], fmt))
            q, y = ggml_quantize_rows(lib, int(__import__("gguf").GGMLQuantizationType[GGML[fmt]]), x, pool)
            if a.real:
                payload = q.tobytes()
                row["encoding"], row["group_size"] = fmt, REAL_BLOCK
            else:
                payload = encode_rowsplit(y, W8[0], W8[2], W8[3])
                row["encoding"], row["group_size"] = W8[1], W8[3]
        elif fmt == "q4mse":
            payload, _ = q4_mse_payload(x)
            row["encoding"], row["group_size"] = L.Q4[1], L.GROUP
        else:
            payload = encode_rowsplit(x, W8[0], W8[2], W8[3])
            row["encoding"], row["group_size"] = W8[1], W8[3]
        xt = torch.from_numpy(x)
        nx = float(torch.linalg.vector_norm(xt.double()))
        if a.real:
            want = n * (k // REAL_BLOCK) * REAL_BLOCK_BYTES[fmt]
            assert len(payload) == want, (name, len(payload), want)
            rel_final[name] = float(np.linalg.norm((y - x).astype(np.float64)) / nx)
        else:
            want = L.row_split_geometry(W8[0] if row["encoding"] == W8[1] else L.Q4[0], (n, k)).payload_bytes
            assert len(payload) == want, (name, len(payload), want)
            deq = L.dequantize_row_split(torch.frombuffer(bytearray(payload), dtype=torch.uint8), W8[0] if row["encoding"] == W8[1] else L.Q4[0], (n, k), dtype=torch.float32)
            rel_final[name] = float(torch.linalg.vector_norm((deq - xt).double()) / nx)
        if y is not None and not a.real:
            rel[name] = float(np.linalg.norm((y - x).astype(np.float64)) / nx)
            if first_check:
                cont = float(torch.linalg.vector_norm((deq - torch.from_numpy(y)).double()) / torch.linalg.vector_norm(torch.from_numpy(y).double()))
                print(f"  container check {name}: |W8(y) - y| / |y| = {cont:.5f}", flush=True)
                assert cont < 0.01, cont
                first_check = False
        else:
            rel[name] = rel_final[name]
        deq4 = L.dequantize_row_split(torch.frombuffer(bytearray(L.row_bytes(base_blob, r)), dtype=torch.uint8), L.Q4[0], (n, k), dtype=torch.float32)
        rel_q4[name] = float(torch.linalg.vector_norm((deq4 - xt).double()) / nx)
        out_rows.append(L.append_row(blob, row, payload))
        print(f"  {row['encoding']:11s} {name:34s} [{n},{k}] relRMS {rel[name]:.4f} (served {rel_final[name]:.4f}, Q4 incumbent {rel_q4[name]:.4f}) "
              f"{len(payload) / 2**20:7.2f} MiB  {time.time() - t0:5.1f}s", flush=True)
    out_view = np.frombuffer(blob, dtype=np.uint8)
    bad = [r_old["name"] for r_new, r_old in zip(out_rows, base_man["tensors"])
           if (r_old["encoding"] != L.Q4[1] or (pat is not None and not pat.search(r_old["name"]))) and L.row_bytes(out_view, r_new) != L.row_bytes(base_blob, r_old)]
    del out_view
    if bad:
        raise SystemExit(f"kept rows not byte-identical to the base: {bad}")

    tot_err = sum(v * v for v in rel_final.values())
    man = dict(base_man)
    man["tensors"] = out_rows
    man["provenance_iq_emulation"] = {
        "purpose": f"DFlash2 drafter whose GEMV rows carry the error of {fmt}",
        "format": fmt, "bits_per_weight_of_format": BPW[fmt],
        "container": ("REAL raw ggml " + fmt + " super-block rows (engine-native; real bytes)") if a.real else "real Q4G64_F16S (MSE scale)" if fmt == "q4mse" else "W8G32_F16S (decoded values; acceptance emulation, NOT a size claim)" if fmt != "w8" else "W8G32_F16S (BF16 source)",
        "rows_requantized": sorted(rel), "rel_rms_format_vs_bf16": rel, "rel_rms_served_vs_bf16": rel_final, "rel_rms_q4_incumbent": rel_q4,
        "mean_rel_rms_served": (tot_err / max(1, len(rel_final))) ** 0.5,
        "kept_rows_byte_identical_to_base": True, "base": a.base, "bf16_source": str(Path(a.bf16) / "model.safetensors"),
        "tool": L.git_state(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    L.write_sidecar(a.out_prefix, man, blob)
    print(f"{len(out_rows)} tensors, {sum(r['bytes'] for r in out_rows):,} B payload -> {a.out_prefix}.sidecar.[json|bin]  ({time.time() - t_all:.0f}s)  "
          f"mean served relRMS {man['provenance_iq_emulation']['mean_rel_rms_served']:.4f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bake")
    b.add_argument("out_prefix")
    b.add_argument("--format", required=True)
    b.add_argument("--base", default=L.DEFAULT_BASE)
    b.add_argument("--bf16", default=L.DEFAULT_BF16)
    b.add_argument("--rows", default="all")
    b.add_argument("--threads", type=int, default=4)
    b.add_argument("--real", action="store_true", help="write the raw ggml IQ rows (real bytes, engine-native encoding) instead of the W8G32 emulation container")
    a = ap.parse_args()
    return cmd_bake(a)


if __name__ == "__main__":
    sys.exit(main())
