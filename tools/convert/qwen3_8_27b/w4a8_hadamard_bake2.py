#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.artifact import layouts as L
from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B
from tools.convert.qwen3_8_27b.w4a8_hadamard_bake import walsh_hadamard, hadamard_rotate, quantize_q4g64


def build(args) -> int:
    torch.set_num_threads(args.threads)
    base, out = Path(args.base), Path(args.out)
    directory, poff = B.parse_container(base)
    H = walsh_hadamard(128)
    if args.identity:
        H = torch.eye(128)
        print("IDENTITY-H mode: requant only, no rotation", flush=True)
    reader = B.RemoteSafetensors()

    targets = []
    for o in directory["objects"]:
        if o.get("kind") != "tensor" or o.get("format") != "Q4G64_F16S":
            continue
        n = o["name"]
        if not n.startswith("text/") or n == "text/output_head":
            continue
        targets.append(o)
    if args.max_objects:
        targets = targets[: args.max_objects]
    print("v2: rotate OFFICIAL BF16 -> single Q4 quant, %d objects" % len(targets), flush=True)

    src = np.memmap(base, dtype=np.uint8, mode="r")
    part = base.with_suffix(".starlight.w4a8h2.part")
    import shutil
    shutil.copyfile(base, part)
    dst = open(part, "r+b")

    prov = []
    t_all = time.time()
    for i, o in enumerate(targets):
        t0 = time.time()
        n_rows, k = o["shape"]
        w_bf16 = B.materialize_bf16(o["name"], reader).float()
        assert tuple(w_bf16.shape) == (n_rows, k), (o["name"], w_bf16.shape)
        w_rot = hadamard_rotate(w_bf16, H)
        codes, scales = quantize_q4g64(w_rot)
        payload_new = L.encode_row_split(codes, scales, "Q4G64_F16S", (n_rows, k))
        assert len(payload_new) == o["bytes"]
        dst.seek(poff + o["offset"])
        dst.write(payload_new)
        w_req = (codes.float() * scales.float().unsqueeze(-1)).reshape(n_rows, k)
        rel_q = ((w_req - w_rot).norm() / w_rot.norm()).item()
        prov.append({"name": o["name"], "rel_quant": round(rel_q, 5),
                     "payload_md5": hashlib.md5(payload_new).hexdigest()})
        if (i + 1) % 8 == 0 or i + 1 == len(targets):
            print("  [%d/%d] %s rel_quant=%.4f (%.0f s, fetch %.1f GB)"
                  % (i + 1, len(targets), o["name"], rel_q, time.time() - t0,
                     reader.bytes_fetched / 1e9), flush=True)
    dst.close()
    del src
    part.rename(out)
    with open(str(out) + ".w4a8h2.provenance.json", "w") as f:
        json.dump({"tool": Path(__file__).name, "objects": len(prov),
                   "max_rel_quant": max(p["rel_quant"] for p in prov),
                   "bytes_fetched": reader.bytes_fetched, "seconds": round(time.time() - t_all, 1)}, f, indent=1)
    print("wrote %s; max rel_quant %.4f; %.0f s" % (out, max(p["rel_quant"] for p in prov), time.time() - t_all), flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-objects", type=int, default=0)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--identity", action="store_true")
    raise SystemExit(build(p.parse_args()))
