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
from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B


def walsh_hadamard(n: int) -> torch.Tensor:
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    assert H.shape[0] == n
    return (H / np.sqrt(n)).float()


def hadamard_rotate(w: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    assert k % H.shape[0] == 0
    b = H.shape[0]
    return w.reshape(n, k // b, b).matmul(H).reshape(n, k)


Q4_MULTS = (1.0, 0.85, 0.75, 0.65)

def quantize_q4g64(w: torch.Tensor, rule: str = "amax", chunk: int = 262144):
    n, k = w.shape
    assert k % 64 == 0
    gpr = k // 64
    codes = torch.empty((n, gpr, 64), dtype=torch.int8)
    scales = torch.empty((n, gpr), dtype=torch.float16)
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        blk = w[r0:r1].reshape(r1 - r0, gpr, 64)
        amax = blk.abs().amax(-1)
        if rule == "amax":
            s = (amax / 7.0).to(torch.float16).float()
        else:
            best_err = None
            best_s = None
            for m in Q4_MULTS:
                sm = ((amax * m / 7.0).to(torch.float16)).float()
                sm_safe = torch.where(sm > 0, sm, torch.ones_like(sm))
                qm = torch.clamp(torch.round(blk / sm_safe.unsqueeze(-1)), -8, 7)
                err = (qm.float() - blk / sm_safe.unsqueeze(-1) * 1.0).square().sum(-1) * (sm_safe * sm_safe)
                rec = qm.float() * sm_safe.unsqueeze(-1)
                err = (rec - blk).square().sum(-1)
                if best_err is None:
                    best_err, best_s = err, sm
                else:
                    take = err < best_err
                    best_err = torch.where(take, err, best_err)
                    best_s = torch.where(take, sm, best_s)
            s = best_s
            for _ in range(2):
                s_safe = torch.where(s > 0, s, torch.ones_like(s))
                q = torch.clamp(torch.round(blk / s_safe.unsqueeze(-1)), -8, 7)
                num = (q.float() * blk).sum(-1)
                den = (q.float() * q.float()).sum(-1).clamp(min=1e-12)
                s = (num / den).to(torch.float16).float().clamp(min=torch.finfo(torch.float16).tiny)
        s_safe = torch.where(s > 0, s, torch.ones_like(s))
        q = torch.clamp(torch.round(blk / s_safe.unsqueeze(-1)), -8, 7)
        codes[r0:r1] = q.to(torch.int8)
        scales[r0:r1] = s.to(torch.float16)
    return codes, scales


def build(args) -> int:
    torch.set_num_threads(args.threads)
    base, out = Path(args.base), Path(args.out)
    directory, poff = B.parse_container(base)
    H = walsh_hadamard(128)

    targets = []
    for o in directory["objects"]:
        if o.get("kind") != "tensor" or o.get("format") != "Q4G64_F16S":
            continue
        n = o["name"]
        if not n.startswith("text/") or n == "text/output_head":
            continue
        assert o["shape"][1] % 128 == 0, (n, o["shape"])
        targets.append(o)
    if args.max_objects:
        targets = targets[: args.max_objects]
    total_gb = sum(o["bytes"] for o in targets) / 1e9
    print("rotating %d Q4G64_F16S objects (%.2f GB payload)" % (len(targets), total_gb), flush=True)

    src = np.memmap(base, dtype=np.uint8, mode="r")
    part = base.with_suffix(".starlight.w4a8h.part")
    shutil.copyfile(base, part)
    dst = open(part, "r+b")

    prov_objects = []
    t_all = time.time()
    for i, o in enumerate(targets):
        t0 = time.time()
        n_rows, k = o["shape"]
        payload = src[poff + o["offset"]: poff + o["offset"] + o["bytes"]].tobytes()
        w = L.dequantize_row_split(payload, "Q4G64_F16S", (n_rows, k), dtype=torch.float32)

        torch.manual_seed(2026_11_12 + i)
        x = torch.randn(k, dtype=torch.float32)
        y_ref = w.matmul(x)
        w_rot = hadamard_rotate(w, H)
        x_rot = (x.reshape(-1, 128) @ H.T.reshape(128, -1)).reshape(k)
        y_rot = w_rot.matmul(x_rot)
        rel_rot = ((y_ref - y_rot).norm() / y_ref.norm()).item()
        assert rel_rot < 1e-4, (o["name"], rel_rot)

        codes, scales = quantize_q4g64(w_rot, rule=args.rule)
        w_req = (codes.float() * scales.float().unsqueeze(-1)).reshape(n_rows, k)
        rel_q = ((w_req - w_rot).norm() / w_rot.norm()).item()

        payload_new = L.encode_row_split(codes, scales, "Q4G64_F16S", (n_rows, k))
        assert len(payload_new) == o["bytes"], (o["name"], len(payload_new), o["bytes"])
        dst.seek(poff + o["offset"])
        dst.write(payload_new)

        prov_objects.append({"name": o["name"], "shape": o["shape"],
                             "rel_rot": round(rel_rot, 7), "rel_quant": round(rel_q, 5),
                             "payload_md5": hashlib.md5(payload_new).hexdigest(),
                             "s": round(time.time() - t0, 1)})
        if (i + 1) % 16 == 0 or i + 1 == len(targets):
            print("  [%d/%d] %s rel_rot=%.1e rel_quant=%.4f (%.0f s)" %
                  (i + 1, len(targets), o["name"], rel_rot, rel_q, time.time() - t0), flush=True)

    dst.close()
    del src
    part_dir, p_off2 = B.parse_container(part)
    assert part.stat().st_size == base.stat().st_size
    pm = np.memmap(part, dtype=np.uint8, mode="r")
    old_by = {o["name"]: o for o in directory["objects"]}
    n_same = n_rot = 0
    for o_new in part_dir["objects"]:
        if "offset" not in o_new:
            continue
        o_old = old_by[o_new["name"]]
        assert (o_new["offset"], o_new["bytes"]) == (o_old["offset"], o_old["bytes"]), o_new["name"]
        h_new = hashlib.md5(pm[p_off2 + o_new["offset"]: p_off2 + o_new["offset"] + o_new["bytes"]].tobytes()).hexdigest()
        if o_new in targets:
            assert h_new == next(p["payload_md5"] for p in prov_objects if p["name"] == o_new["name"])
            n_rot += 1
        else:
            h_old = hashlib.md5(src_base_slice(base, poff, o_old)).hexdigest()
            assert h_new == h_old, o_new["name"]
            n_same += 1
    del pm
    part.rename(out)

    prov = {"tool": Path(__file__).name,
            "tool_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "base": str(base), "out": str(out), "hadamard": "128x128 block-diagonal, normalized",
            "quant_law": "per-64 symmetric amax/7, fp16 RNE",
            "objects_rotated": len(prov_objects),
            "max_rel_quant": max(p["rel_quant"] for p in prov_objects),
            "mean_rel_quant": round(sum(p["rel_quant"] for p in prov_objects) / len(prov_objects), 5),
            "objects_byte_equal": n_same, "seconds": round(time.time() - t_all, 1),
            "objects": prov_objects}
    with open(str(out) + ".w4a8h.provenance.json", "w") as f:
        json.dump(prov, f, indent=1)
    print("wrote %s (%.3f GB): %d objects rotated, %d byte-equal; max rel_quant %.4f; %.0f s"
          % (out, out.stat().st_size / 1e9, n_rot, n_same, prov["max_rel_quant"], time.time() - t_all), flush=True)
    return 0


def src_base_slice(base: Path, poff: int, o: dict) -> bytes:
    with open(base, "rb") as f:
        f.seek(poff + o["offset"])
        return f.read(o["bytes"])


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--base", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--max-objects", type=int, default=0)
    b.add_argument("--rule", choices=("amax", "mse"), default="amax")
    b.add_argument("--threads", type=int, default=16)
    args = p.parse_args()
    if args.cmd == "build":
        return build(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
