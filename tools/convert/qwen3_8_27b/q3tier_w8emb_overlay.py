#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from tools.artifact.layouts import encode_row_split
from tools.artifact.numeric import QUANT_FORMATS
from tools.convert.common.quantize import quantize_matrix

SOURCE = "/media/alice/models/a4_r2_stream/outside.safetensors"
SOURCE_KEY = "model.language_model.embed_tokens.weight"
ROW_CHUNK = 4096
REL_SSE_GATE = 0.005


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="base q3-tier .starlight artifact")
    ap.add_argument("--dst", required=True, help="output .starlight artifact")
    ap.add_argument(
        "--weights-id", default="NEW groupwise-q3tier-w8emb-src@017b9c7a"
    )
    ap.add_argument("--sourcedir-key", default=f"{SOURCE}:{SOURCE_KEY}")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    spec = QUANT_FORMATS["W8G32_F16S"]
    path, key = args.sourcedir_key.rsplit(":", 1)
    manifest = {
        "tool": "q3tier_w8emb_overlay.py",
        "law": "canonical W8G32 (quantize_matrix: f16 scales before code selection) from source stream",
        "source": args.sourcedir_key,
        "base": args.src,
        "weights_id": args.weights_id,
        "tensors": {},
    }
    started = time.perf_counter()
    with Artifact.open(args.src) as src:
        obj = src.find("text/token_embedding")
        n, k = int(obj.shape[0]), int(obj.shape[1])
        assert (n, k) == (248320, 5120), (n, k)
        blob_chunks: list[bytes] = []
        sq_total = 0.0
        err_total = 0.0
        with safe_open(path, framework="pt") as f:
            w = f.get_slice(key)
            for r0 in range(0, n, ROW_CHUNK):
                rows = min(ROW_CHUNK, n - r0)
                x = w[r0 : r0 + rows].float()
                q = quantize_matrix(x, spec, device=args.device)
                codes = q.codes.reshape(rows, -1, spec.group_size)
                scales = q.scales.to(torch.float16)
                blob_chunks.append(
                    encode_row_split(codes, scales, spec, (rows, k))
                )
                recon = (
                    codes.to(torch.float32)
                    * scales.to(torch.float32).unsqueeze(-1)
                )
                xr = x.reshape(rows, -1, spec.group_size)
                err_total += ((recon - xr) ** 2).sum().item()
                sq_total += (xr**2).sum().item()
                del x, q, codes, scales, recon, xr
        rel = err_total / max(sq_total, 1e-12)
        blob = b"".join(blob_chunks)
        expected_bytes = n * (k // spec.group_size) * (spec.group_size + 2)
        assert len(blob) == expected_bytes, (len(blob), expected_bytes)
        assert rel <= REL_SSE_GATE, f"W8 emb relSSE {rel:.6f} > {REL_SSE_GATE} gate"
        print(f"  W8EMB text/token_embedding relSSE={rel:.6f} bytes={len(blob)}", flush=True)

        specs = []
        for o in src.objects:
            if isinstance(o, TensorObject):
                fmt, shape = (
                    (spec.name, (n, k))
                    if o.name == "text/token_embedding"
                    else (o.format, tuple(o.shape))
                )
                specs.append(
                    TensorSpec(name=o.name, shape=shape, format=fmt, layout=o.layout)
                )
            else:
                specs.append(
                    ResourceSpec(name=o.name, encoding=o.encoding, bytes=o.bytes)
                )
        staging = args.dst + ".partial"
        writer = ArtifactWriter(
            staging, ArtifactIdentity(src.identity.model_id, args.weights_id), specs
        )
        try:
            for o in src.objects:
                if o.name == "text/token_embedding":
                    writer.write(o.name, blob)
                    manifest["tensors"][o.name] = {
                        "method": "w8emb-source-encode",
                        "rel_sse": round(rel, 6),
                        "bytes": len(blob),
                    }
                else:
                    writer.write(o.name, bytes(src.payload(o.name)))
            print(f"done in {time.perf_counter() - started:.0f}s")
        finally:
            Path(staging + ".manifest.json").write_text(json.dumps(manifest, indent=1))
        Path(staging).rename(args.dst)
        Path(staging + ".manifest.json").rename(args.dst + ".manifest.json")
        print(f"renamed {staging} -> {args.dst}")


if __name__ == "__main__":
    main()
