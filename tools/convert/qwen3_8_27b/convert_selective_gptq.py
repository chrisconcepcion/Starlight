from __future__ import annotations

import argparse
import math
import sys
import time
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
from tools.artifact.layouts import dequantize_row_split, encode_row_split
from tools.convert.common.gptq import GPTQQuantizer

HIDDEN = 5120


def target_layers(name: str) -> bool:
    if not name.startswith("text/layers/") or name.split("/")[3] != "gdn" or not name.endswith(
        "/value_z"
    ):
        return False
    return 4 <= int(name.split("/")[2]) <= 59


def load_calibration(cal_dir: Path, layer: int) -> torch.Tensor:
    f = cal_dir / f"layer_{layer}.bin"
    if not f.exists():
        sys.exit(f"FATAL: no calibration dump for layer {layer}: {f}")
    n_bytes = f.stat().st_size
    n = n_bytes // (HIDDEN * 2)
    if n < 128:
        sys.exit(f"FATAL: layer {layer}: only {n} samples (<128) in {f}")
    with open(f, "rb") as fh:
        blob = fh.read()
    x = torch.frombuffer(blob, dtype=torch.float16).view(n, HIDDEN).clone()
    print(f"  layer {layer}: {n} calibration samples")
    return x.float()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="/media/alice/models/qwen3_8_27b.ninfer")
    p.add_argument("--dst", default="/media/alice/models/qwen3_8_27b_selq4_gptq.ninfer")
    p.add_argument("--cal-dir", required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    cal_dir = Path(a.cal_dir)

    src = Path(a.src)
    print(f"Opening {src}")
    with Artifact(src) as art:
        identity = art.identity
        specs = []
        targets = {}
        for obj in art.objects:
            if isinstance(obj, TensorObject):
                layer = None
                if obj.name.startswith("text/layers/") and obj.name.count("/") >= 3:
                    layer = int(obj.name.split("/")[2])
                conv = target_layers(obj.name) and obj.format == "Q5G64_F16S"
                if conv:
                    assert layer is not None
                    targets[obj.name] = layer
                specs.append(
                    TensorSpec(
                        name=obj.name,
                        shape=obj.shape,
                        format="Q4G64_F16S" if conv else obj.format,
                        layout=obj.layout,
                    )
                )
            else:
                specs.append(ResourceSpec(name=obj.name, encoding=obj.encoding, bytes=obj.bytes))

        if not targets:
            sys.exit("FATAL: no conversion targets found — bad scope?")
        print(f"{len(targets)} targets: {sorted(set(targets.values()))[0]}..{sorted(set(targets.values()))[-1]}")

        t0 = time.time()
        with ArtifactWriter(a.dst, ArtifactIdentity(identity.model_id, identity.weights_id), specs) as w:
            for obj in art.objects:
                raw = bytes(art.payload(obj.name))
                if obj.name in targets:
                    layer = targets[obj.name]
                    with torch.no_grad():
                        mat = dequantize_row_split(raw, obj.format, obj.shape, device=a.device)
                        x = load_calibration(cal_dir, layer).to(a.device)
                        q = GPTQQuantizer(mat)
                        q.add_batch(x)
                        codes, scales = q.quantize()
                        encoded = encode_row_split(codes, scales, "Q4G64_F16S", obj.shape)
                        del mat, x, q, codes, scales
                        torch.cuda.empty_cache()
                    w.write(obj.name, encoded)
                    print(f"  [{targets and sorted(targets)[0]}] {obj.name} (L{layer}) done {time.time()-t0:.0f}s")
                else:
                    w.write(obj.name, raw)

    print(f"Done in {time.time()-t0:.0f}s -> {a.dst}")


if __name__ == "__main__":
    main()
