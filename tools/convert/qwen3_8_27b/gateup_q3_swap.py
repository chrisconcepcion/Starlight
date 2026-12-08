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
from tools.artifact.numeric import Q3G64_F16S
from tools.artifact.layouts import (
    block_scale_geometry,
    encode_row_split,
    unswizzle_nvfp4_scales,
)
from tools.convert.qwen3_8_27b.bake_p2_nvfp4 import (
    _E2M1,
    fp8_decode,
)
from tools.convert.qwen3_8_27b.convert_iq3 import (
    encode_tensor,
    quantize_rowsplit,
)
from tools.artifact.layouts import dequantize_row_split

GATE_ROWS, GATE_COLS = 34816, 5120
CHUNK_ROWS = 4096


def dequant_nvfp4_chunked(payload: bytes, shape: tuple[int, int]):
    n, k = shape
    g = block_scale_geometry("NVFP4", shape)
    buf = np.frombuffer(payload, dtype=np.uint8)
    codes = buf[: g.code_plane_bytes].reshape(n, k // 2)
    stored = torch.from_numpy(
        buf[g.scale_plane_offset: g.scale_plane_offset + g.scale_plane_bytes].copy())
    scales = unswizzle_nvfp4_scales(stored, shape).numpy()
    G = struct.unpack("<f", payload[g.weight_divisor_offset: g.weight_divisor_offset + 4])[0]
    sd = fp8_decode(scales).astype(np.float64)
    lo = _E2M1[(codes & 0xF)].astype(np.float64)
    hi = _E2M1[(codes >> 4)].astype(np.float64)
    del codes, scales
    sdr = np.repeat(sd, 8, axis=1)
    del sd
    for r0 in range(0, n, CHUNK_ROWS):
        r1 = min(n, r0 + CHUNK_ROWS)
        rec = np.empty((r1 - r0, k), dtype=np.float32)
        rec[:, 0::2] = (lo[r0:r1] * sdr[r0:r1] / G).astype(np.float32)
        rec[:, 1::2] = (hi[r0:r1] * sdr[r0:r1] / G).astype(np.float32)
        yield rec
        del rec
    del lo, hi, sdr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()
    manifest: dict[str, object] = {"src": args.src, "tensors": {}}
    tensors: dict[str, object] = manifest["tensors"]

    with Artifact.open(args.src) as src:
        print("identity:", src.identity, flush=True)
        specs: list = []
        writes: list[tuple[str, bytes]] = []

        def emit(name, blob, spec, rule, extra=None):
            specs.append(spec)
            writes.append((name, blob))
            row = {"bytes": len(blob), "rule": rule}
            if extra:
                row.update(extra)
            tensors[name] = row

        n_expected = sum(1 for o in src.objects
                         if isinstance(o, TensorObject)
                         and o.name.startswith("text/layers/") and o.name.endswith("mlp/gate_up"))
        n_gate = 0
        cos_min, cos_sum = 1.0, 0.0
        for obj in src.objects:
            if isinstance(obj, ResourceObject):
                blob = bytes(src.payload(obj.name))
                emit(obj.name, blob,
                     ResourceSpec(obj.name, obj.encoding, obj.bytes),
                     "resource passthrough")
                continue
            assert isinstance(obj, TensorObject)
            name = obj.name
            if name.endswith("mlp/gate_up_projection/input_scale_divisor"):
                tensors[name] = {"bytes": 0,
                                 "rule": "DROPPED: Q3 gate_up takes no divisor (loader: format door)"}
                continue
            if (name.endswith("mlp/gate_up") and name.startswith("text/layers/")):
                assert tuple(obj.shape) == (GATE_ROWS, GATE_COLS), obj.shape
                assert obj.format == "NVFP4", (name, obj.format)
                raw = bytes(src.payload(name))
                blocks = [b for b in dequant_nvfp4_chunked(raw, (GATE_ROWS, GATE_COLS))]
                del raw
                w = np.concatenate(blocks, axis=0)
                del blocks
                wt = torch.from_numpy(w)
                q = quantize_rowsplit(wt, Q3G64_F16S)
                del wt
                blob = encode_tensor(q, (GATE_ROWS, GATE_COLS))
                del q
                w2 = dequantize_row_split(blob, 'Q3G64_F16S', (GATE_ROWS, GATE_COLS),
                                          dtype=torch.float32).numpy()
                a = w[:4096].reshape(-1).astype(np.float64)
                b = w2[:4096].reshape(-1).astype(np.float64)
                cos = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                del w, w2, a, b
                emit(name, blob, TensorSpec(name, (GATE_ROWS, GATE_COLS), "Q3G64_F16S",
                                            "row-split-k128-v1"),
                     "in-artifact NVFP4 dequant -> Q3G64 (double-quant, documented)",
                     {"sample_cos": cos})
                cos_min, cos_sum = min(cos_min, cos), cos_sum + cos
                n_gate += 1
                print(f"  [gate_up {n_gate}/{n_expected}] {name} {len(blob)/1e6:.1f} MB cos={cos:.6f}",
                      flush=True)
                continue
            blob = bytes(src.payload(name))
            emit(name, blob, TensorSpec(name, tuple(obj.shape), obj.format, obj.layout),
                 "byte-copy")
            del blob
        assert n_gate == n_expected, (n_gate, n_expected)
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
    manifest["gate_up_layers"] = n_gate
    manifest["sample_cos_min"] = cos_min
    manifest["sample_cos_mean"] = cos_sum / n_gate
    manifest["seconds"] = round(time.perf_counter() - t0, 1)
    with open(args.dst + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print("manifest:", args.dst + ".manifest.json", flush=True)


if __name__ == "__main__":
    main()
