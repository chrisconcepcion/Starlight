from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

import numpy as np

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
from tools.artifact.layouts import row_split_geometry
from tools.convert.qwen3_8_27b.bake_p2_nvfp4 import (
    NVFP4_CHUNK_ROWS,
    encode_nvfp4_payload,
    quantize_nvfp4_stream,
)

DRAFT_NAME = "text/draft_head"
DRAFT_ROWS, DRAFT_COLS = 131072, 5120


def dequant_q4g64_chunked(payload: bytes, shape: tuple[int, int], chunk_rows: int):
    n, k = shape
    g = row_split_geometry("Q4G64_F16S", shape)
    gpr = g.groups_per_row
    assert k == gpr * 64, (k, gpr)
    buf = np.frombuffer(payload, dtype=np.uint8)
    code_plane = buf[: n * gpr * 32].reshape(n, gpr, 32)
    scales = np.frombuffer(payload[g.scale_offset: g.scale_offset + n * gpr * 2],
                           dtype=np.float16).reshape(n, gpr).astype(np.float32)
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        codes = code_plane[r0:r1].astype(np.int32)
        lo = np.where((codes & 0x8) != 0, (codes & 0xF) - 16, codes & 0xF)
        hi = np.where((codes & 0x80) != 0, (codes >> 4) - 16, (codes >> 4) & 0xF)
        vals = np.empty((r1 - r0, gpr, 64), dtype=np.float32)
        vals[:, :, 0::2] = lo
        vals[:, :, 1::2] = hi
        vals *= scales[r0:r1, :, None]
        yield vals.reshape(r1 - r0, k)
        del codes, lo, hi, vals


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

        for obj in src.objects:
            if isinstance(obj, ResourceObject):
                blob = bytes(src.payload(obj.name))
                emit(obj.name, blob,
                     ResourceSpec(obj.name, obj.encoding, obj.bytes),
                     "resource passthrough")
                continue
            assert isinstance(obj, TensorObject)
            name = obj.name
            if name == DRAFT_NAME:
                assert tuple(obj.shape) == (DRAFT_ROWS, DRAFT_COLS), obj.shape
                assert obj.format == "Q4G64_F16S", obj.format
                raw = bytes(src.payload(name))
                factory = lambda: dequant_q4g64_chunked(
                    raw, (DRAFT_ROWS, DRAFT_COLS), NVFP4_CHUNK_ROWS)
                codes, scales, G, cos = quantize_nvfp4_stream(
                    factory, DRAFT_ROWS, DRAFT_COLS, "draft_head NVFP4")
                del raw
                blob = encode_nvfp4_payload(codes, scales, G, (DRAFT_ROWS, DRAFT_COLS))
                del codes, scales
                emit(name, blob, TensorSpec(name, (DRAFT_ROWS, DRAFT_COLS), "NVFP4",
                                            "blockscale-k16-m128x4-v1"),
                     "in-artifact Q4G64 dequant -> NVFP4 (double-quant, documented)",
                     {"sample_cos": cos, "G": G})
                div = DRAFT_NAME + "/input_scale_divisor"
                emit(div, struct.pack("<f", 1.0),
                     TensorSpec(div, (), "FP32", "contiguous-le-v1"),
                     "NVFP4 input divisor 1.0 (cancels in alpha math, output_head precedent)")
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


if __name__ == "__main__":
    main()
