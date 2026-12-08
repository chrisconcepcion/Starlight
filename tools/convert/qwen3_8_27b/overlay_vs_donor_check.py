#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
from tools.artifact.layouts import dequantize_row_split
from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B

HALF = 17408


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--layers", required=True, help="A-B or a single layer")
    ap.add_argument("--falsify-layer-shift", action="store_true", help="compare artifact layer L with donor layer L+1: must come out RED")
    a = ap.parse_args()
    import os
    llama = os.environ.get("LLAMA_TREE", "/home/alice/wt-llama-dflash2")
    if os.path.isdir(os.path.join(llama, "gguf-py")):
        sys.path.insert(0, os.path.join(llama, "gguf-py"))
    import gguf
    lo, _, hi = a.layers.partition("-")
    layers = list(range(int(lo), int(hi or lo) + 1))
    directory, poff = B.parse_container(Path(a.artifact))
    by = {o["name"]: o for o in directory["objects"]}
    mm = np.memmap(a.artifact, dtype=np.uint8, mode="r")
    rd = gguf.GGUFReader(a.donor, "r")
    dt = {t.name: t for t in rd.tensors}
    bad = 0
    for L in layers:
        o = by["text/layers/%d/mlp/gate_up" % L]
        fmt, (R, C) = o["format"], o["shape"]
        pay = bytes(mm[poff + o["offset"]: poff + o["offset"] + o["bytes"]])
        art = dequantize_row_split(pay, fmt, (R, C), dtype=torch.float32).to(torch.float16).numpy()
        DL = L + 1 if a.falsify_layer_shift else L
        g = np.asarray(dt["blk.%d.ffn_gate.weight" % DL].data).reshape(HALF, C)
        u = np.asarray(dt["blk.%d.ffn_up.weight" % DL].data).reshape(HALF, C)
        eg, eu = int(np.count_nonzero(art[:HALF] != g)), int(np.count_nonzero(art[HALF:] != u))
        ok = eg == 0 and eu == 0
        bad += 0 if ok else 1
        print("  %s layer %2d (%s): %d gate / %d up values differ" % ("PASS" if ok else "FAIL", L, fmt, eg, eu))
    verdict = "GREEN" if bad == 0 else "RED (%d layers differ)" % bad
    print("overlay_vs_donor_check%s: %s" % (" (falsifier: layer shift)" if a.falsify_layer_shift else "", verdict))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
