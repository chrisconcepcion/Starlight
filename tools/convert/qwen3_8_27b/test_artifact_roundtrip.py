from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from tools.artifact.container import Artifact, ArtifactIdentity, ArtifactWriter, TensorSpec
from tools.artifact import layouts, numeric
from tools.convert.qwen3_8_27b.convert_iq3 import encode_tensor, quantize_rowsplit

MODEL_ID = "q3q2-rt-test"
WEIGHTS_ID = "q3q2-rt-test"


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


def _test_qformat(fmt: str, n: int, k: int) -> None:
    torch.manual_seed(1234)
    shape = (n, k)
    x = torch.randn(n, k, dtype=torch.bfloat16)

    spec = numeric.QUANT_FORMATS[fmt]
    qt = quantize_rowsplit(x, spec)
    codes, scales = qt.codes, qt.scales
    payload = encode_tensor(qt, shape)

    spec = TensorSpec(name="mix/ffn/q3", shape=shape, format=fmt, layout="row-split-k128-v1")
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "model.starlight"
        with ArtifactWriter(
            path, ArtifactIdentity(MODEL_ID, WEIGHTS_ID), [spec]
        ) as writer:
            writer.write("mix/ffn/q3", payload)

        with Artifact(path) as art:
            obj = art.find("mix/ffn/q3")
            assert obj.format == fmt, obj.format
            raw = bytes(art.payload(obj))
            got_scales, got_codes = layouts.decode_row_split_codes(raw, fmt, shape)
            recon = layouts.dequantize_row_split(raw, fmt, shape)

    code_mismatch = int((got_codes.cpu() != codes.cpu()).sum())
    cos = _cosine(recon.cpu(), x.cpu())
    print(
        f"{fmt}: payload={len(payload)}B code_mismatch={code_mismatch} "
        f"cosine(x,dequant)={cos:.5f}"
    )
    assert code_mismatch == 0, f"{fmt} code round-trip mismatch"
    assert torch.isfinite(recon).all()
    assert cos >= 0.60, f"{fmt} decode quality unexpectedly low: {cos}"


def main() -> None:
    _test_qformat("Q3G64_F16S", n=4, k=256)
    _test_qformat("Q2G64_F16S", n=4, k=256)
    _test_qformat("Q4G64_F16S", n=4, k=256)
    _test_qformat("Q5G64_F16S", n=4, k=256)
    print("OK: converter -> .starlight -> reader -> decode round-trips for Q3/Q2/Q4/Q5")


if __name__ == "__main__":
    main()
