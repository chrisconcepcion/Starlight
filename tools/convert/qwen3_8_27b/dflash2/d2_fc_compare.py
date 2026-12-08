#!/usr/bin/env python3
import sys

D2 = "/home/alice/ninfer/worktrees/"
REF = D2 + "/tools/convert/qwen3_8_27b/dflash2"
sys.path.insert(0, REF)
sys.path.insert(0, D2)

import torch

import d2_engine_oracle as o

H, FR, T, N = 5120, 25600, 6, 2


def cos(a, b):
    return torch.nn.functional.cosine_similarity(
        a.reshape(-1).double().unsqueeze(0), b.reshape(-1).double().unsqueeze(0)).item()


def main():
    rows = o.rows_torch(o.MANIFEST, {"fc.weight", "enc.output_norm.weight"})
    fc = rows["fc.weight"].double()
    en = rows["enc.output_norm.weight"][0].double()

    taps = o.read_bf16("/tmp/d2raw.r0").reshape(12, FR).t().contiguous().double()
    canon = o.rms_norm_cols(fc @ taps, en)
    eng = o.read_bf16("/tmp/d2stage.r0.fused").reshape(12, H).t().contiguous()
    fresh = o.read_bf16("/tmp/d2iso_fc.raw").reshape(12, H).t().contiguous()

    per = {"fresh": fresh, "canonical": canon, "engine": eng}
    for name, v in per.items():
        print(f"{name:9s}: rms(out) mean|.| = {v.abs().mean():.4f} max|.| = {v.abs().max():.3f}")
    print(f"cos(fresh, canonical) = {cos(fresh, canon):+.6f}   <== kernel sanity")
    print(f"cos(fresh, engine)    = {cos(fresh, eng):+.6f}   <== runtime state vs fresh")
    print(f"cos(canonical, engine)= {cos(canon, eng):+.6f}   (§22.59 baseline: ~0.30)")
    per_col = [cos(fresh[:, c], eng[:, c]) for c in range(12)]
    print("fresh-vs-engine per column:", " ".join(f"{c:+.3f}" for c in per_col))


if __name__ == "__main__":
    main()
