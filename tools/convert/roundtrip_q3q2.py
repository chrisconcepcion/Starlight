from __future__ import annotations

import math
import torch

from tools.artifact.numeric import Q3G64_F16S, Q2G64_F16S
from tools.artifact.layouts import (
    encode_row_split,
    decode_row_split_codes,
    dequantize_row_split,
)
from tools.convert.common.quantize import canonical_scale_words


def quantize_rowsplit(x: torch.Tensor, spec) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = x.shape
    g = spec.group_size
    assert k % g == 0
    groups = k // g
    xg = x.reshape(n, groups, g).to(torch.float32)
    max_abs = xg.abs().amax(dim=-1)
    scale, reciprocal = canonical_scale_words(max_abs, int(spec.qmax))
    codes = torch.round(xg * reciprocal.unsqueeze(-1)).clamp(spec.qmin, spec.qmax)
    return codes.to(torch.int32), scale


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def run(spec, name: str, n: int = 4, k: int = 256, seed: int = 0) -> None:
    torch.manual_seed(seed)
    x = (torch.randn(n, k) * 0.7)
    codes, scales = quantize_rowsplit(x, spec)
    codes_i8 = codes.clamp(-128, 127).to(torch.int8)
    payload = encode_row_split(codes_i8, scales, spec, (n, k))
    d_scales, d_codes = decode_row_split_codes(payload, spec, (n, k))
    code_err = int((d_codes.int() != codes.int()).sum())
    recon = dequantize_row_split(payload, spec, (n, k))
    cos = cosine(x, recon)
    print(
        f"{name}: payload={len(payload)}B  code_mismatch={code_err}  "
        f"cosine(x,dequant)={cos:.5f}  max_abs_diff={(x-recon).abs().max().item():.4f}"
    )
    assert code_err == 0, f"{name}: code round-trip mismatch"
    assert cos > 0.5, f"{name}: dequant cosine catastrophic: {cos}"


if __name__ == "__main__":
    run(Q3G64_F16S, "Q3G64_F16S")
    run(Q2G64_F16S, "Q2G64_F16S")
    print("OK: Q3/Q2 artifact encode/decode round-trips")
