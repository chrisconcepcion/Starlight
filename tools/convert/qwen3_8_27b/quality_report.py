from __future__ import annotations

import argparse
from collections import defaultdict

import torch

from tools.artifact.container import Artifact, TensorObject
from tools.artifact.layouts import dequantize_row_split
from tools.artifact.numeric import QUANT_FORMATS
from tools.convert.common.safetensors import ShardReader


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--src", required=True)
    parser.add_argument("--max-per-format", type=int, default=0,
                        help="0 = all tensors; N = first N per format (sampling)")
    args = parser.parse_args()

    reader = ShardReader(args.src)
    art = Artifact.open(args.artifact)
    stats: dict[str, list[float]] = defaultdict(list)
    worst: dict[str, tuple[float, str]] = {}
    n_done = 0
    for obj in art.objects:
        if not isinstance(obj, TensorObject) or obj.layout != "row-split-k128-v1":
            continue
        fmt = QUANT_FORMATS[obj.format]
        if args.max_per_format and len(stats[obj.format]) >= args.max_per_format:
            continue
        t = reader.get(obj.name).float()
        payload = art.payload(obj)
        recon = dequantize_row_split(payload, fmt, tuple(obj.shape))
        cos = cosine(t, recon)
        stats[obj.format].append(cos)
        if obj.format not in worst or cos < worst[obj.format][0]:
            worst[obj.format] = (cos, obj.name)
        n_done += 1
        del t, payload, recon
    reader.close()

    print(f"report on {n_done} quantized tensors (lane A: quant quality)\n")
    print(f"{'format':14s} {'n':>5s} {'mean':>8s} {'min':>8s} {'p50':>8s}  worst tensor")
    for fmt in sorted(stats):
        v = sorted(stats[fmt])
        mean = sum(v) / len(v)
        print(f"{fmt:14s} {len(v):5d} {mean:8.5f} {v[0]:8.5f} {v[len(v)//2]:8.5f}  "
              f"{worst[fmt][1]}")
    tot = [c for v in stats.values() for c in v]
    print(f"\noverall: n={len(tot)} mean={sum(tot)/len(tot):.5f} min={min(tot):.5f}")


if __name__ == "__main__":
    main()
