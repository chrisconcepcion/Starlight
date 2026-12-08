from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from tools.artifact.layouts import (
    dequantize_row_split,
    encode_row_split,
    row_split_geometry,
    split_row_planes,
)
from tools.artifact.numeric import QUANT_FORMATS

TIER_MAP: dict[str, str] = {
    "mlp/down": "Q3G64_F16S",
    "gdn/output": "Q3G64_F16S",
    "attention/output": "Q3G64_F16S",
    
    "text/token_embedding": "Q3G64_F16S",
}
OUT_WEIGHTS_ID = "groupwise-q3"
CHUNK_ROWS = 4096


def role_of(name: str) -> str:
    return "/".join(name.split("/")[3:]) if name.startswith("text/layers/") else name


def _requant_stream(
    payload: bytes, src_fmt: str, shape: tuple[int, ...], dst_fmt: str, sample_rows: int = 0
):
    src_spec = QUANT_FORMATS[src_fmt]
    dst_spec = QUANT_FORMATS[dst_fmt]
    g = dst_spec.group_size
    n, k = shape
    if k % g:
        raise ValueError(f"{shape}: K not divisible by {g}")
    geom = row_split_geometry(src_spec, shape)
    code_chunks: list[torch.Tensor] = []
    scale_chunks: list[torch.Tensor] = []
    _requant_stream.cos = None
    for r0 in range(0, n, CHUNK_ROWS):
        rows = min(CHUNK_ROWS, n - r0)
        planes = split_row_planes(payload, geom, r0, rows)
        x = dequantize_row_split(planes, src_spec, (rows, k), dtype=torch.float32)
        take_sample = sample_rows and r0 == 0
        if take_sample:
            a = x[:sample_rows].reshape(-1).double()
        xg = x.reshape(rows, k // g, g)
        max_abs = xg.abs().amax(dim=-1)
        scale = (max_abs / float(dst_spec.qmax)).clamp_min(1e-12).to(torch.float16)
        codes = (
            torch.round(xg / scale.unsqueeze(-1).float())
            .clamp(dst_spec.qmin, dst_spec.qmax)
            .clamp(-128, 127)
            .to(torch.int8)
        )
        if take_sample:
            b = (
                codes[:sample_rows].double() * scale[:sample_rows].double().unsqueeze(-1)
            ).reshape(-1)
            _requant_stream.cos = float((a @ b) / (a.norm() * b.norm() + 1e-12))
        code_chunks.append(codes)
        scale_chunks.append(scale)
        del x, xg
    all_codes = torch.cat(code_chunks, dim=0)
    all_scales = torch.cat(scale_chunks, dim=0)
    blob = encode_row_split(all_codes, all_scales, dst_spec, (n, k))
    del all_codes, all_scales, code_chunks, scale_chunks
    return blob


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tiers", default="v1", choices=["v1", "full"],
                    help="v1=Q3-only (default); full adds codebook-Q2 roles (v2, WIP)")
    args = ap.parse_args()

    tier_map = dict(TIER_MAP)
    if args.tiers == "full":
        tier_map.update({"gdn/value_z": "Q2G64_F16S", "text/token_embedding": "Q2G64_F16S"})
        print("NOTE: --tiers full uses naive-RTN Q2 (weak, cos~0.78); v2 codebook pending.")

    src = Artifact(args.src)
    specs = []
    for obj in src.objects:
        if isinstance(obj, TensorObject):
            fmt = tier_map.get(role_of(obj.name), obj.format)
            specs.append(
                TensorSpec(name=obj.name, shape=tuple(obj.shape), format=fmt, layout=obj.layout)
            )
        else:
            specs.append(ResourceSpec(name=obj.name, encoding=obj.encoding, bytes=obj.bytes))

    ident = ArtifactIdentity("qwen3.8-27b", OUT_WEIGHTS_ID)
    writer = ArtifactWriter(args.dst, ident, specs)
    changed = 0
    cos_log: dict[str, float] = {}
    try:
        for i, (obj, spec) in enumerate(zip(src.objects, specs)):
            retiered = isinstance(obj, TensorObject) and spec.format != obj.format
            if retiered:
                blob = _requant_stream(
                    bytes(src.payload(obj.name)), obj.format, tuple(obj.shape),
                    spec.format, sample_rows=256,
                )
                writer.write(spec.name, blob)
                del blob
                cos_log[obj.name] = _requant_stream.cos
                changed += 1
            else:
                writer.write(spec.name, bytes(src.payload(obj.name)))
            if (i + 1) % 200 == 0:
                print(f"  wrote {i+1}/{len(src.objects)}", flush=True)
    finally:
        src.close()
    writer.finish()
    print(f"requant_iq3[{args.tiers}]: wrote {len(specs)} objects ({changed} retiered) -> {args.dst}")
    low = sorted((c, nm) for nm, c in cos_log.items() if c is not None)[:5]
    for c, nm in low:
        print(f"  min-cos {c:.5f}  {nm}")
    print(f"output size: {Path(args.dst).stat().st_size/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
