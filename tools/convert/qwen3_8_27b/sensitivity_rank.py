from __future__ import annotations

import json
import struct
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/alice/ninfer/repo")
from tools.artifact.container import Artifact, TensorObject
from tools.artifact.numeric import Q3G64_F16S, Q2G64_F16S, Q4G64_F16S
from tools.artifact.layouts import (
    block_scale_geometry,
    dequantize_row_split,
    encode_row_split,
    unswizzle_nvfp4_scales,
)
from tools.convert.qwen3_8_27b.bake_p2_nvfp4 import _E2M1, fp8_decode
from tools.convert.qwen3_8_27b.convert_iq3 import (
    encode_tensor,
    quantize_rowsplit,
)

ART = "/media/alice/models/p2_bake_2026-09-22/qwen3_8_27b_p2nvfp4_q3gateup.ninfer"
SAMPLE_ROWS = 4096
BYTES_PER_ELEM = {"Q3G64_F16S": 26 / 64, "Q2G64_F16S": 18 / 64, "Q4G64_F16S": 34 / 64}
ROW_SPLIT = {"Q3G64_F16S", "Q2G64_F16S", "Q4G64_F16S"}


def dequant_nvfp4_sample(payload: bytes, shape: tuple[int, int]) -> np.ndarray:
    n, k = shape
    g = block_scale_geometry("NVFP4", shape)
    buf = np.frombuffer(payload, dtype=np.uint8)
    codes = buf[: g.code_plane_bytes].reshape(n, k // 2)
    stored = torch.from_numpy(
        buf[g.scale_plane_offset: g.scale_plane_offset + g.scale_plane_bytes].copy())
    scales = unswizzle_nvfp4_scales(stored, shape).numpy()
    G = struct.unpack("<f", payload[g.weight_divisor_offset:
                                    g.weight_divisor_offset + 4])[0]
    sd = fp8_decode(scales).astype(np.float64)
    lo = _E2M1[(codes & 0xF)].astype(np.float64)[:SAMPLE_ROWS]
    hi = _E2M1[(codes >> 4)].astype(np.float64)[:SAMPLE_ROWS]
    sdr = np.repeat(sd[:SAMPLE_ROWS], 8, axis=1)
    rec = np.empty((min(SAMPLE_ROWS, n), k), dtype=np.float32)
    rec[:, 0::2] = (lo * sdr / G).astype(np.float32)
    rec[:, 1::2] = (hi * sdr / G).astype(np.float32)
    return rec


def dequant_rowsplit_sample(payload: bytes, spec_name: str,
                            shape: tuple[int, int]) -> np.ndarray:
    w = dequantize_row_split(payload, spec_name, shape, dtype=torch.float32).numpy()
    return np.ascontiguousarray(w[:SAMPLE_ROWS])


def roundtrip_cos(w: np.ndarray, spec) -> float:
    wt = torch.from_numpy(w)
    codes, scales = quantize_rowsplit(wt, spec)
    blob = encode_tensor((codes, scales), (w.shape[0], w.shape[1]))
    w2 = dequantize_row_split(blob, spec.name, (w.shape[0], w.shape[1]),
                              dtype=torch.float32).numpy()
    a = w.reshape(-1).astype(np.float64)
    b = w2.reshape(-1).astype(np.float64)
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    rows: list[dict] = []
    t0 = time.perf_counter()
    with Artifact.open(ART) as src:
        for obj in src.objects:
            if not isinstance(obj, TensorObject):
                continue
            name, fmt, shape = obj.name, obj.format, tuple(obj.shape)
            if len(shape) != 2 or shape[0] < 256 or shape[1] < 1024:
                continue
            raw = bytes(src.payload(name))
            mb_now = len(raw) / 1e6
            if fmt == "NVFP4":
                w = dequant_nvfp4_sample(raw, shape)
                del raw
            elif fmt in ROW_SPLIT:
                w = dequant_rowsplit_sample(raw, fmt, shape)
                del raw
            else:
                continue
            specs = [Q3G64_F16S, Q2G64_F16S]
            if fmt == "Q2G64_F16S":
                specs = [Q2G64_F16S]
            row = {"name": name, "fmt": fmt, "shape": shape, "mb_now": round(mb_now, 1)}
            for spec in specs:
                row[f"cos_{spec.name[:2].lower()}"] = round(roundtrip_cos(w, spec), 6)
                per = BYTES_PER_ELEM[spec.name]
                row[f"mb_{spec.name[:2].lower()}"] = round(shape[0] * shape[1] * per / 1e6, 1)
            rows.append(row)
            del w
            cos_q3 = row.get("cos_q3", float("nan"))
            cos_q2 = row.get("cos_q2", float("nan"))
            print(f"[{time.perf_counter() - t0:6.0f}s] {name} {fmt} "
                  f"q3={cos_q3:.5f} q2={cos_q2:.5f} ({mb_now:.1f} MB)", flush=True)

    import re
    def cls(n: str) -> str:
        return re.sub(r"layers/\d+", "layers/*", n)

    print("\n=== PER-TENSOR (sorted by cos_q2 ascending = most q2-sensitive last-word) ===")
    for r in sorted(rows, key=lambda r: r.get("cos_q2", 9)):
        print(json.dumps(r))
    print("\n=== PER-CLASS SUMMARY (min / mean) ===")
    classes: dict[str, list[dict]] = {}
    for r in rows:
        classes.setdefault(cls(r["name"]), []).append(r)
    tot_now = tot_q3 = tot_q2 = 0.0
    for k in sorted(classes, key=lambda k: -sum(r["mb_now"] for r in classes[k])):
        rs = classes[k]
        mb = sum(r["mb_now"] for r in rs)
        q3 = sum(r.get("mb_q3", r["mb_now"]) for r in rs)
        q2 = sum(r.get("mb_q2", r["mb_now"]) for r in rs)
        tot_now += mb
        tot_q3 += q3
        tot_q2 += q2
        c3 = [r["cos_q3"] for r in rs if "cos_q3" in r]
        c2 = [r["cos_q2"] for r in rs if "cos_q2" in r]
        f3 = f"{min(c3):.5f}/{sum(c3)/len(c3):.5f}" if c3 else "-"
        f2 = f"{min(c2):.5f}/{sum(c2)/len(c2):.5f}" if c2 else "-"
        n = len(rs)
        print(f"{n:3d}x {k:52s} now={mb:8.1f}MB q3={q3:8.1f} q2={q2:8.1f} "
              f"cos_q3(min/mean)={f3} cos_q2={f2}")
    print(f"\nTOTAL (ranked classes): now={tot_now/1000:.2f}GB "
          f"all-q3={tot_q3/1000:.2f}GB all-q2={tot_q2/1000:.2f}GB")


if __name__ == "__main__":
    main()
