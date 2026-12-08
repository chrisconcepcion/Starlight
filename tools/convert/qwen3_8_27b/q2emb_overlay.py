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
from tools.artifact.numeric import QUANT_FORMATS
from tools.convert.qwen3_8_27b.convert_iq3 import quantize_rowsplit
from tools.convert.qwen3_8_27b.l2_gdn_overlay import l2_encode
from tools.artifact.layouts import encode_row_split

SOURCE = "/media/alice/models/a4_r2_stream/outside.safetensors"
SOURCE_KEY = "model.language_model.embed_tokens.weight"
ROW_CHUNK = 8192


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="base user-recipe .starlight artifact")
    ap.add_argument("--dst", required=True, help="output .starlight artifact")
    ap.add_argument("--weights-id", default="NEW groupwise-user-recipe-q2emb-src@017b9c7a")
    ap.add_argument("--sourcedir-key", default=f"{SOURCE}:{SOURCE_KEY}")
    args = ap.parse_args()

    spec = QUANT_FORMATS["Q2G64_F16S"]
    path, key = args.sourcedir_key.rsplit(":", 1)
    manifest = {
        "tool": "q2emb_overlay.py",
        "law": "SSE-optimal divisor Q2G64 (l2_encode) from BF16 source; naive canonical law = 0.5156 relSSE (banked)",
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
        code_chunks: list[torch.Tensor] = []
        scale_chunks: list[torch.Tensor] = []
        sq_total = 0.0
        err_total = 0.0
        with safe_open(path, "pt") as f:
            w = f.get_tensor(key)
        assert tuple(w.shape) == (n, k) and w.dtype in (torch.bfloat16, torch.float16)
        w = w.to(torch.float32)
        for r0 in range(0, n, ROW_CHUNK):
            rows = min(ROW_CHUNK, n - r0)
            x = w[r0 : r0 + rows]
            codes_c, scales_c, rel_c = l2_encode(x, spec)
            recon = (
                codes_c.reshape(rows, -1, spec.group_size).to(torch.float32)
                * scales_c.to(torch.float32).unsqueeze(-1)
            )
            xr = x.reshape(rows, -1, spec.group_size)
            err_total += ((recon - xr) ** 2).sum().item()
            sq_total += (xr**2).sum().item()
            code_chunks.append(codes_c.reshape(rows, -1))
            scale_chunks.append(scales_c)
            del x, recon, xr
        rel = err_total / max(sq_total, 1e-12)
        cos_src = None
        del w
        codes = torch.cat(code_chunks).reshape(n, k // spec.group_size, spec.group_size)
        scales = torch.cat(scale_chunks)
        blob = encode_row_split(codes, scales, spec, (n, k))
        expected_bytes = n * (k // 64) * 18
        assert len(blob) == expected_bytes, (len(blob), expected_bytes)
        assert rel <= 0.175, f"Q2 emb relSSE {rel:.5f} > 0.175 gate (SSE-optimal law; naive canonical law measured 0.5156 — banked as a datum)"

        specs = []
        for o in src.objects:
            if isinstance(o, TensorObject):
                fmt, shape = (spec.name, (n, k)) if o.name == "text/token_embedding" else (
                    o.format,
                    tuple(o.shape),
                )
                specs.append(TensorSpec(name=o.name, shape=shape, format=fmt, layout=o.layout))
            else:
                specs.append(ResourceSpec(name=o.name, encoding=o.encoding, bytes=o.bytes))
        writer = ArtifactWriter(
            args.dst, ArtifactIdentity(src.identity.model_id, args.weights_id), specs
        )
        try:
            for o in src.objects:
                if o.name == "text/token_embedding":
                    writer.write(o.name, blob)
                    manifest["tensors"][o.name] = {
                        "method": "q2emb-source-encode",
                        "rel_sse": round(rel, 5),
                        "bytes": len(blob),
                    }
                    print(f"  Q2EMB {o.name} relSSE={rel:.5f} bytes={len(blob)}", flush=True)
                else:
                    writer.write(o.name, bytes(src.payload(o.name)))
            print(f"done in {time.perf_counter() - started:.0f}s")
        finally:
            Path(args.dst + ".manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
