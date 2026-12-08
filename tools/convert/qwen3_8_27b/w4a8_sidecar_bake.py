#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.artifact import layouts as L
from tools.convert.qwen3_8_27b.w4a8_hadamard_bake import (
    hadamard_rotate,
    quantize_q4g64,
    walsh_hadamard,
)


def build(args) -> int:
    torch.set_num_threads(args.threads)
    base_json, base_bin = Path(args.base), Path(args.bin)
    sidecar = json.load(open(base_json))
    H = walsh_hadamard(128)

    targets = [t for t in sidecar['tensors'] if t.get('encoding') == 'q4g64_f16s']
    print("rotating %d sidecar Q4G64 tensors (%.1f MB)"
          % (len(targets), sum(t['bytes'] for t in targets) / 1e6), flush=True)

    src = np.memmap(base_bin, dtype=np.uint8, mode='r')
    part_bin = base_bin.with_suffix('.sidecar.hrot.part')
    shutil.copyfile(base_bin, part_bin)
    dst = open(part_bin, 'r+b')

    prov = []
    t_all = time.time()
    for i, t in enumerate(targets):
        n, k = t['shape']
        assert k % 128 == 0, (t['name'], k)
        payload = src[t['offset']: t['offset'] + t['bytes']].tobytes()
        w = L.dequantize_row_split(payload, "Q4G64_F16S", (n, k), dtype=torch.float32)

        torch.manual_seed(20261114 + i)
        x = torch.randn(k, dtype=torch.float32)
        y_ref = w.matmul(x)
        w_rot = hadamard_rotate(w, H)
        x_rot = (x.reshape(-1, 128) @ H).reshape(k)
        y_rot = w_rot.matmul(x_rot)
        rel_rot = ((y_ref - y_rot).norm() / (y_ref.norm() + 1e-9)).item()
        assert rel_rot < 1e-4, (t['name'], rel_rot)

        codes, scales = quantize_q4g64(w_rot)
        payload_new = L.encode_row_split(codes, scales, "Q4G64_F16S", (n, k))
        assert len(payload_new) == t['bytes'], (t['name'], len(payload_new), t['bytes'])
        dst.seek(t['offset'])
        dst.write(payload_new)
        w_req = (codes.float() * scales.float().unsqueeze(-1)).reshape(n, k)
        rel_q = ((w_req - w_rot).norm() / (w_rot.norm() + 1e-9)).item()
        prov.append({"name": t['name'], "rel_rot": round(rel_rot, 7),
                     "rel_quant": round(rel_q, 5),
                     "payload_md5": hashlib.md5(payload_new).hexdigest()})
        print("  [%d/%d] %s rel_rot=%.1e rel_quant=%.4f"
              % (i + 1, len(targets), t['name'], rel_rot, rel_q), flush=True)
    dst.close()
    del src

    pm = np.memmap(part_bin, dtype=np.uint8, mode='r')
    sm = np.memmap(base_bin, dtype=np.uint8, mode='r')
    covered = [(t['offset'], t['offset'] + t['bytes']) for t in targets]
    covered.sort()
    pos = 0
    n_same = 0
    for lo, hi in covered:
        if lo > pos:
            if not np.array_equal(pm[pos:lo], sm[pos:lo]):
                raise SystemExit(f"BYTE PROOF FAILED: gap [{pos},{lo}) differs")
            n_same += lo - pos
        pos = hi
    if pos < len(sm):
        if not np.array_equal(pm[pos:], sm[pos:]):
            raise SystemExit("BYTE PROOF FAILED: tail differs")
        n_same += len(sm) - pos
    for t, p in zip(targets, prov):
        got = hashlib.md5(pm[t['offset']: t['offset'] + t['bytes']].tobytes()).hexdigest()
        assert got == p['payload_md5'], t['name']
    del pm, sm
    assert part_bin.stat().st_size == base_bin.stat().st_size

    sidecar['q4_hadamard_rotated'] = True
    sidecar['q4_hadamard_provenance'] = {
        "tool": Path(__file__).name,
        "tool_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
        "base_bin": str(base_bin), "tensors": len(prov),
        "max_rel_quant": max(p['rel_quant'] for p in prov),
        "seconds": round(time.time() - t_all, 1),
        "objects": prov,
    }
    out_json = Path(args.out_json)
    with open(out_json, 'w') as f:
        json.dump(sidecar, f, indent=1)
    shutil.move(str(part_bin), args.out_bin)
    print("wrote %s + %s; max rel_quant %.4f; %.0f s"
          % (out_json, args.out_bin, max(p['rel_quant'] for p in prov), time.time() - t_all), flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True, help='original sidecar .json')
    p.add_argument('--bin', required=True, help='original sidecar .bin')
    p.add_argument('--out-json', required=True)
    p.add_argument('--out-bin', required=True)
    p.add_argument('--threads', type=int, default=16)
    return build(p.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
