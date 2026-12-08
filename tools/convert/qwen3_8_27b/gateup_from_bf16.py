#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from tools.artifact.container import Artifact, ArtifactWriter, ResourceObject, ResourceSpec, TensorObject, TensorSpec
from tools.artifact.layouts import dequantize_row_split
from tools.artifact.numeric import Q3G64_F16S, Q4G64_F16S
from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen3_8_27b.convert_iq3 import encode_tensor, quantize_rowsplit

ROWS, COLS, HALF = 34816, 5120, 17408
NAME_RE = re.compile(r"^text/layers/(\d+)/mlp/gate_up$")


def parse_layers(s: str) -> set[int]:
    out: set[int] = set()
    for part in [p for p in s.replace(" ", "").split(",") if p]:
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--hf", required=True, help="the BF16 HF checkpoint directory (model.safetensors.index.json)")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--q4-layers", default="", help="layers whose gate_up becomes Q4G64, e.g. 40-63 or 0-3,56-63 (default: none)")
    ap.add_argument("--all-q4", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="self-test: stop after this many gate_up layers (no output written)")
    a = ap.parse_args()
    t0 = time.perf_counter()
    q4 = set(range(64)) if a.all_q4 else parse_layers(a.q4_layers)
    hf = ShardReader(a.hf)
    manifest: dict = {"src": a.src, "hf": a.hf, "q4_layers": sorted(q4), "layers": {}}
    done = 0
    with Artifact.open(a.src) as src:
        identity = src.identity
        plan = []
        for obj in src.objects:
            if isinstance(obj, TensorObject) and NAME_RE.match(obj.name):
                assert tuple(obj.shape) == (ROWS, COLS), (obj.name, obj.shape)
                plan.append((obj, "gate_up"))
            else:
                plan.append((obj, "copy"))
        n_gu = sum(1 for _, k in plan if k == "gate_up")
        assert n_gu == 64, f"expected 64 text-layer gate_up tensors, found {n_gu}"

        def make(obj, layer: int):
            base = f"model.language_model.layers.{layer}.mlp."
            g, u = hf.get(base + "gate_proj.weight"), hf.get(base + "up_proj.weight")
            assert tuple(g.shape) == (HALF, COLS) and tuple(u.shape) == (HALF, COLS), (g.shape, u.shape)
            w = torch.cat([g, u], dim=0).to(torch.float32)
            del g, u
            rec: dict = {}
            old_fmt = obj.format
            old = bytes(src.payload(obj.name))
            if old_fmt in ("Q3G64_F16S", "Q4G64_F16S"):
                rec["cos_old_vs_bf16"] = cos(dequantize_row_split(old, old_fmt, (ROWS, COLS), dtype=torch.float32), w)
                if rec["cos_old_vs_bf16"] < 0.9:
                    raise SystemExit(f"layer {layer}: the in-artifact gate_up does not match the BF16 gate+up rows (cos {rec['cos_old_vs_bf16']:.3f}): row order or wrong checkpoint")
            del old
            fmt = Q4G64_F16S if layer in q4 else Q3G64_F16S
            blob = encode_tensor(quantize_rowsplit(w, fmt), (ROWS, COLS))
            rec["format"] = fmt.name
            rec["bytes"] = len(blob)
            rec["cos_new_vs_bf16"] = cos(dequantize_row_split(blob, fmt.name, (ROWS, COLS), dtype=torch.float32), w)
            del w
            return blob, TensorSpec(obj.name, (ROWS, COLS), fmt.name, "row-split-k128-v1"), rec

        specs = []
        for obj, kind in plan:
            if kind == "gate_up":
                layer = int(NAME_RE.match(obj.name).group(1))
                fmt = Q4G64_F16S if layer in q4 else Q3G64_F16S
                specs.append(TensorSpec(obj.name, (ROWS, COLS), fmt.name, "row-split-k128-v1"))
            elif isinstance(obj, ResourceObject):
                specs.append(ResourceSpec(obj.name, obj.encoding, obj.bytes))
            else:
                specs.append(TensorSpec(obj.name, tuple(obj.shape), obj.format, obj.layout))
        if a.limit:
            for obj, kind in plan:
                if kind == "gate_up" and done < a.limit:
                    layer = int(NAME_RE.match(obj.name).group(1))
                    _, _, rec = make(obj, layer)
                    done += 1
                    print(f"  [self-test {done}] layer {layer} {rec}", flush=True)
            print("self-test done, nothing written")
            return 0
        os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
        writer = ArtifactWriter(a.dst, identity, specs)
        total = 0
        for i, (obj, kind) in enumerate(plan):
            if kind == "gate_up":
                layer = int(NAME_RE.match(obj.name).group(1))
                blob, spec, rec = make(obj, layer)
                assert spec == specs[i], (spec, specs[i])
                manifest["layers"][str(layer)] = rec
                done += 1
                print(f"  [gate_up {done}/64] layer {layer} {rec['format']} {len(blob)/1e6:.1f} MB cos old {rec.get('cos_old_vs_bf16', float('nan')):.5f} -> new {rec['cos_new_vs_bf16']:.5f}", flush=True)
            else:
                blob = bytes(src.payload(obj.name))
            writer.write(obj.name, blob)
            total += len(blob)
            del blob
            if i % 300 == 0:
                print(f"... {i}/{len(plan)}", flush=True)
        writer.finish()
    manifest["out_bytes"] = total
    manifest["seconds"] = round(time.perf_counter() - t0, 1)
    with open(a.dst + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print(f"FINISH {a.dst} {total / 1e9:.3f} GB in {manifest['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
