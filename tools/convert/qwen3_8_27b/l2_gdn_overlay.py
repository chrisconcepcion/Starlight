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
from tools.convert.common.quantize import canonical_scale_words
from tools.artifact.layouts import encode_row_split

SOURCE_DIR = "/media/alice/models/a4_r2_stream"
DIVISOR_GRID = [round(1.2 + 0.05 * i, 2) for i in range(97)]
GATE_REL_SSE = 0.175


def dequant_fp8_blockscale(path: str, key_w: str, key_s: str) -> torch.Tensor:
    with safe_open(path, "pt") as f:
        w = f.get_tensor(key_w).to(torch.float32)
        s = f.get_tensor(key_s).to(torch.float32)
    R, C = w.shape
    return w * s.repeat_interleave(R // s.shape[0], 0).repeat_interleave(C // s.shape[1], 1)


def l2_encode(x: torch.Tensor, spec, row_chunk: int = 1024):
    n, k = x.shape
    g = spec.group_size
    assert k % g == 0
    groups = k // g
    all_codes = torch.empty((n, k), dtype=torch.int8)
    all_scales = torch.empty((n, groups), dtype=torch.float16)
    err_total = 0.0
    sq_total = 0.0
    for r0 in range(0, n, row_chunk):
        rows = min(row_chunk, n - r0)
        xg = x[r0 : r0 + rows].reshape(rows * groups, g).contiguous()
        mx = xg.abs().amax(dim=-1)
        best_sse = None
        best_codes = None
        best_scales = None
        for d in DIVISOR_GRID:
            scale, recip = canonical_scale_words(mx / d, int(spec.qmax))
            s = scale.to(torch.float32)
            codes = torch.round(xg * recip.unsqueeze(-1)).clamp(spec.qmin, spec.qmax)
            err = xg - codes * s.unsqueeze(-1)
            sse = (err ** 2).sum(dim=-1)
            if best_sse is None:
                best_sse, best_codes, best_scales = sse, codes, s
            else:
                take = sse < best_sse
                best_sse = torch.where(take, sse, best_sse)
                best_codes = torch.where(take.unsqueeze(-1), codes, best_codes)
                best_scales = torch.where(take, s, best_scales)
        err_total += best_sse.sum().item()
        sq_total += (xg ** 2).sum().item()
        all_codes[r0 : r0 + rows] = (
            best_codes.reshape(rows, groups, g).to(torch.int8).reshape(rows, k)
        )
        all_scales[r0 : r0 + rows] = best_scales.reshape(rows, groups).to(torch.float16)
        del xg, mx, best_sse, best_codes, best_scales
    rel = err_total / max(sq_total, 1e-12)
    return all_codes, all_scales, rel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="base q2tier .starlight artifact")
    ap.add_argument("--dst", required=True, help="output .starlight artifact")
    ap.add_argument("--weights-id", default="NEW groupwise-q2-tier-l2-src@017b9c7a")
    ap.add_argument("--sourcedir", default=SOURCE_DIR)
    args = ap.parse_args()

    spec = QUANT_FORMATS["Q2G64_F16S"]
    manifest = {
        "tool": "l2_gdn_overlay.py",
        "law": "SSE-optimal divisor RTN, dense grid 1.2..6.0 step 0.05, f16 canonical scales",
        "gate_rel_sse": GATE_REL_SSE,
        "base": args.src,
        "weights_id": args.weights_id,
        "tensors": {},
    }
    started = time.perf_counter()
    with Artifact.open(args.src) as src:
        specs = []
        for obj in src.objects:
            if isinstance(obj, TensorObject):
                specs.append(
                    TensorSpec(name=obj.name, shape=tuple(obj.shape), format=obj.format,
                               layout=obj.layout)
                )
            else:
                specs.append(ResourceSpec(name=obj.name, encoding=obj.encoding,
                                          bytes=obj.bytes))
        writer = ArtifactWriter(
            args.dst, ArtifactIdentity(src.identity.model_id, args.weights_id), specs
        )
        n_l2 = 0
        try:
            for obj in src.objects:
                name = obj.name
                if not isinstance(obj, TensorObject) or (
                    "/gdn/" not in name
                    or ("query_key" not in name and "value_z" not in name)
                ):
                    writer.write(name, bytes(src.payload(name)))
                    continue
                layer = int(name.split("/")[2])
                role = "query_key" if "query_key" in name else "value_z"
                shard = f"{args.sourcedir}/layers-{layer}.safetensors"
                qkv = dequant_fp8_blockscale(
                    shard,
                    f"model.language_model.layers.{layer}.linear_attn.in_proj_qkv.weight",
                    f"model.language_model.layers.{layer}.linear_attn.in_proj_qkv.weight_scale_inv",
                )
                if role == "query_key":
                    x = qkv[0:4096]
                else:
                    z = dequant_fp8_blockscale(
                        shard,
                        f"model.language_model.layers.{layer}.linear_attn.in_proj_z.weight",
                        f"model.language_model.layers.{layer}.linear_attn.in_proj_z.weight_scale_inv",
                    )
                    x = torch.cat([qkv[4096:10240], z], dim=0)
                codes, scales, rel = l2_encode(x, spec)
                if rel > GATE_REL_SSE:
                    raise SystemExit(
                        f"L2 GATE FAIL: {name} relSSE {rel:.5f} > {GATE_REL_SSE} — aborting bake"
                    )
                g = spec.group_size
                blob = encode_row_split(
                    codes.reshape(x.shape[0], x.shape[1] // g, g), scales, spec,
                    tuple(obj.shape),
                )
                if len(blob) != obj.bytes:
                    raise SystemExit(
                        f"SIZE FALSIFIER FAIL: {name} encoded {len(blob)} != {obj.bytes}"
                    )
                writer.write(name, blob)
                n_l2 += 1
                manifest["tensors"][name] = {
                    "method": "l2-source-encode",
                    "rel_sse": round(rel, 5),
                    "rows": int(x.shape[0]),
                }
                print(f"  L2 {name} relSSE={rel:.5f} ({n_l2}/96)", flush=True)
            print(f"done: {n_l2} tensors re-encoded in {time.perf_counter() - started:.0f}s")
        finally:
            Path(args.dst + ".manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
