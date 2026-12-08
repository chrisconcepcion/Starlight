#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from safetensors import safe_open
from tools.artifact.layouts import dequantize_row_split
from tools.convert.qwen3_8_27b.dflash2 import vocab_map as vocab_map_mod
from tools.convert.qwen3_8_27b.dflash2.emit_sidecar_from_recipe import build_name_map

FORMATS = {"w8g32_f16s": "W8G32_F16S", "q4g64_f16s": "Q4G64_F16S"}
VOCAB_INDEXED = ("selector_predecessor.weight", "selector_successor.weight")


def decode_row(row: dict, blob: np.memmap) -> torch.Tensor:
    enc = row["encoding"]
    payload = bytes(blob[row["offset"]: row["offset"] + row["bytes"]])
    if enc in FORMATS:
        return dequantize_row_split(payload, FORMATS[enc], tuple(row["shape"]),
                                    dtype=torch.float32)
    if enc == "bf16":
        u16 = np.frombuffer(payload, dtype=np.uint16).astype(np.uint32) << 16
        return torch.from_numpy(u16.view(np.float32).copy())
    if enc == "f16":
        return torch.from_numpy(np.frombuffer(payload, dtype=np.float16).astype(np.float32))
    raise ValueError(f"unsupported encoding {enc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="dir with the official model.safetensors")
    ap.add_argument("--sidecar", action="append", required=True, metavar="LABEL=PREFIX")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--vocab-map", default="", help="new_to_old int32 .npy for pruned-vocab sidecars")
    args = ap.parse_args()
    new_to_old = np.load(args.vocab_map).astype(np.int64) if args.vocab_map else None

    names = {v: k for k, v in build_name_map().items()}
    cars = {}
    for spec in args.sidecar:
        label, prefix = spec.split("=", 1)
        manifest = json.load(open(prefix + ".sidecar.json"))
        blob = np.memmap(prefix + ".sidecar.bin", dtype=np.uint8, mode="r")
        vs = manifest.get("vocab_space", {"kind": "original"})
        if vs.get("kind") == "pruned":
            if new_to_old is None:
                raise SystemExit(f"{label}: pruned vocab_space sidecar needs --vocab-map")
            got = vocab_map_mod.map_sha256(new_to_old)
            if got != vs.get("map_sha256"):
                raise SystemExit(f"{label}: --vocab-map sha256 {got[:16]} != manifest map_sha256 "
                                 f"{str(vs.get('map_sha256'))[:16]}")
            print(f"{label}: pruned vocab_space verified against map {got[:16]} "
                  f"({len(new_to_old)} rows, tokenizer {str(vs.get('target_tokenizer_sha256'))[:16]})")
        cars[label] = ({r["name"]: r for r in manifest["tensors"]}, blob, vs.get("kind") == "pruned")

    result: dict[str, dict] = {label: {} for label in cars}
    with safe_open(str(Path(args.source) / "model.safetensors"), framework="pt") as f:
        for side_name in sorted(names):
            src = f.get_tensor(names[side_name]).to(torch.float32).reshape(-1)
            denom = float(torch.linalg.vector_norm(src))
            for label, (rows, blob, pruned) in cars.items():
                row = rows.get(side_name)
                if row is None:
                    continue
                dec = decode_row(row, blob).reshape(-1)
                ref = src
                if pruned and side_name in VOCAB_INDEXED:
                    cols = int(row["shape"][-1])
                    ref = torch.from_numpy(vocab_map_mod.remap_rows(src.reshape(-1, cols).numpy(), new_to_old)).reshape(-1)
                if dec.numel() != ref.numel():
                    raise SystemExit(f"{label}:{side_name}: {dec.numel()} != {ref.numel()}")
                rden = float(torch.linalg.vector_norm(ref))
                diff = float(torch.linalg.vector_norm(dec - ref))
                cos = float(torch.dot(dec, ref) / (torch.linalg.vector_norm(dec) * rden + 1e-30))
                result[label][side_name] = {"enc": row["encoding"], "rel_rms": diff / (rden + 1e-30),
                                            "cos": cos, "elements": int(ref.numel())}

    labels = list(cars)
    print(f"{'tensor':34s} " + " ".join(f"{l + ' relRMS':>16s}" for l in labels))
    agg = {l: [0.0, 0.0] for l in labels}
    for side_name in sorted(names):
        vals = []
        for label in labels:
            r = result[label].get(side_name)
            vals.append("-" if r is None else f"{r['rel_rms']:.5f} ({r['enc'][:3]})")
        if side_name.startswith("blk.") and not side_name.startswith("blk.0."):
            continue
        print(f"{side_name:34s} " + " ".join(f"{v:>16s}" for v in vals))
    print("\nsummary over GEMV-class rows (mean rel_rms, element-weighted):")
    for label in labels:
        gem = [(v["rel_rms"], v["elements"]) for v in result[label].values()
               if v["enc"] in FORMATS]
        w = sum(e for _, e in gem)
        print(f"  {label:12s} rows={len(gem):2d} mean rel_rms = "
              f"{sum(r * e for r, e in gem) / max(w, 1):.5f}  worst = {max(r for r, _ in gem):.5f}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
