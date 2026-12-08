from __future__ import annotations

import argparse
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch

from tools.artifact.numeric import (
    Q1G64_F16S,
    Q2G64_F16S,
    Q3G64_F16S,
    Q4G64_F16S,
    Q5G64_F16S,
    QuantFormat,
)
from tools.artifact.layouts import (
    decode_row_split_codes,
    dequantize_row_split,
    encode_row_split,
)
from tools.artifact.container import ArtifactIdentity, ArtifactWriter, TensorSpec
from tools.convert.common.quantize import canonical_scale_words
from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen3_8_27b.iq3_recipe_map import recipe_format_for

LLAMA_TO_FORMAT = {
    "iq3_xxs": Q3G64_F16S,
    "q3_K": Q3G64_F16S,
    "iq3_s": Q3G64_F16S,
    "iq2_s": Q2G64_F16S,
    "q4_K": Q4G64_F16S,
    "iq4_xs": Q4G64_F16S,
    "q5_K": Q5G64_F16S,
    "q1": Q1G64_F16S,
}


def parse_recipe(path: str) -> dict[str, QuantFormat]:
    out: dict[str, QuantFormat] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            name, _, llama_type = line.partition("=")
            name = name.strip()
            llama_type = llama_type.strip()
            if name not in out:
                fmt = LLAMA_TO_FORMAT_LC.get(llama_type.lower())
            if fmt is None:
                raise KeyError(f"unknown llama quant type {llama_type!r} for {name!r}")
            out[name] = fmt
    return out


LLAMA_TO_FORMAT_LC = {k.lower(): v for k, v in LLAMA_TO_FORMAT.items()}


@dataclass(frozen=True, slots=True)
class QuantizedTensor:
    codes: torch.Tensor
    scales: torch.Tensor
    format: QuantFormat


def quantize_rowsplit(x: torch.Tensor, spec: QuantFormat) -> QuantizedTensor:
    n, k = x.shape
    g = spec.group_size
    if k % g != 0:
        raise ValueError(f"K={k} not divisible by group_size={g}")
    groups = k // g
    xg = x.reshape(n, groups, g).to(torch.float32)
    if spec.bits == 1:
        scale = xg.abs().mean(dim=-1).clamp_min(1e-12).to(torch.float16)
        codes = torch.where(xg >= 0, 1, -1).to(torch.int8)
        return QuantizedTensor(codes=codes, scales=scale, format=spec)
    max_abs = xg.abs().amax(dim=-1)
    scale, reciprocal = canonical_scale_words(max_abs, int(spec.qmax))
    codes = torch.round(xg * reciprocal.unsqueeze(-1)).clamp(spec.qmin, spec.qmax)
    return QuantizedTensor(
        codes=codes.clamp(-128, 127).to(torch.int8),
        scales=scale,
        format=spec,
    )


def encode_tensor(qt: QuantizedTensor, shape: tuple[int, int]) -> bytes:
    return encode_row_split(qt.codes, qt.scales, qt.format, shape)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def selftest() -> None:
    cases = {
        "Q3G64_F16S": Q3G64_F16S,
        "Q2G64_F16S": Q2G64_F16S,
        "Q4G64_F16S": Q4G64_F16S,
        "Q5G64_F16S": Q5G64_F16S,
    }
    torch.manual_seed(0)
    for name, spec in cases.items():
        x = torch.randn(8, 512) * (0.5 + 0.5 * torch.rand(8, 1))
        qt = quantize_rowsplit(x, spec)
        payload = encode_tensor(qt, (8, 512))
        d_scales, d_codes = decode_row_split_codes(payload, spec, (8, 512))
        assert int((d_codes.int() != qt.codes.int()).sum()) == 0, f"{name}: code mismatch"
        recon = dequantize_row_split(payload, spec, (8, 512))
        cos = cosine(x, recon)
        print(
            f"{name}: bytes={len(payload)}  code_roundtrip=OK  "
            f"cosine={cos:.5f}  (naive RTN quality)"
        )
        assert cos > 0.5, f"{name}: catastrophic dequant cosine {cos}"
    print("OK: convert_iq3 recipe->quant->encode->decode round-trips")


def convert_model(
    src_dir: str,
    recipe_path: str,
    output_path: str,
    model_id: str = "qwen3_8_27b_iq3",
    weights_id: str = "q3q2-fp8src",
    tmp_dir: str | None = None,
) -> list[TensorSpec]:
    import shutil
    import tempfile

    recipe = parse_recipe(recipe_path)
    reader = ShardReader(src_dir)
    scratch = Path(tempfile.mkdtemp(prefix="iq3conv_", dir=tmp_dir))
    specs: list[TensorSpec] = []
    try:
        quant_count = 0
        for i, name in enumerate(sorted(reader.names)):
            t = reader.get(name)
            fmt = (
                recipe_format_for(name, recipe)
                if (t.dim() == 2 and t.shape[-1] % 64 == 0)
                else None
            )
            tmp = scratch / f"{i:05d}.bin"
            if fmt is not None:
                x = t.float()
                del t
                n, k = x.shape
                qt = quantize_rowsplit(x, fmt)
                del x
                payload = encode_tensor(qt, (n, k))
                del qt
                tmp.write_bytes(payload)
                del payload
                specs.append(
                    TensorSpec(name=name, shape=(n, k), format=fmt.name, layout="row-split-k128-v1")
                )
                quant_count += 1
            else:
                shape = tuple(t.shape)
                tb = t.to(torch.bfloat16).contiguous().view(torch.uint8).flatten()
                del t
                with open(tmp, "wb") as fh:
                    fh.write(memoryview(tb.numpy()).tobytes())
                del tb
                specs.append(
                    TensorSpec(
                        name=name,
                        shape=shape,
                        format="BF16",
                        layout="contiguous-le-v1",
                    )
                )
            if (i + 1) % 200 == 0:
                print(f"  encoded {i+1}/{len(reader.names)} tensors", flush=True)
        reader.close()
        writer = ArtifactWriter(output_path, ArtifactIdentity(model_id, weights_id), specs)
        with writer:
            for j, spec in enumerate(specs):
                with open(scratch / f"{j:05d}.bin", "rb") as fh:
                    writer.write(spec.name, fh.read())
        print(
            f"convert_model: wrote {len(specs)} tensors ({quant_count} quantized) -> {output_path}"
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return specs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=str, help="qwen38_iq3_types.txt path")
    parser.add_argument("--selftest", action="store_true", help="round-trip self-test")
    parser.add_argument("--convert", type=str, metavar="OUT.starlight",
                        help="convert --src safetensors dir to a mixed Q3/Q2 .starlight")
    parser.add_argument("--src", type=str, help="safetensors model dir for --convert")
    parser.add_argument("--model-id", type=str, default="qwen3_8_27b_iq3")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        return
    if args.convert:
        if not args.src or not args.recipe:
            parser.error("--convert requires --src and --recipe")
        convert_model(args.src, args.recipe, args.convert, model_id=args.model_id)
        return
    if args.recipe:
        mapping = parse_recipe(args.recipe)
        print(f"parsed {len(mapping)} tensor -> format rules")
        for name, fmt in mapping.items():
            print(f"  {name} -> {fmt.name}")
        return
    parser.print_help()


if __name__ == "__main__":
    main()
