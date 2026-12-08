#!/usr/bin/env python3
import sys

D2 = "/home/alice/ninfer/worktrees/"
REF = D2 + "/tools/convert/qwen3_8_27b/dflash2"
sys.path.insert(0, REF)
sys.path.insert(0, D2)

import torch

import d2_engine_oracle as o

N, K, T = 1280, 5120, 16
ROW = "blk.0.attn_conv_proj.weight"


def cos(a, b):
    a = a.double().flatten()
    b = b.double().flatten()
    return float(torch.dot(a, b) / (a.norm() * b.norm()))


def main():
    fresh_flat = o.read_bf16("/tmp/d2iso.out.raw")
    eng_flat = o.read_bf16("/tmp/d2blk0.r0.proj")
    h_flat = o.read_bf16("/tmp/d2blk0.r0.h")
    assert fresh_flat.numel() == N * T and h_flat.numel() == K * T, "dump size mismatch"

    w = o.rows_torch(o.MANIFEST, {ROW})[ROW]
    h_nt = h_flat.reshape(T, K).t()
    canon = (w @ h_nt).t().reshape(-1)

    c_fe = cos(fresh_flat, eng_flat)
    c_fc = cos(fresh_flat, canon)
    c_ec = cos(eng_flat, canon)
    print(f"cos(fresh, engine)   = {c_fe:+.4f}   |fresh|max {fresh_flat.abs().max():.3f}")
    print(f"cos(fresh, canonical)= {c_fc:+.4f}   |canon|max {canon.abs().max():.3f}")
    print(f"cos(engine,canonical)= {c_ec:+.4f}   |engine|max {eng_flat.abs().max():.3f}")

    close = lambda c: c > 0.999
    if close(c_fc) and close(c_fe):
        print("VERDICT: fresh == engine == canonical — §22.56's divergence was a "
              "dump/compare ARTIFACT; re-open the evidence chain.")
    elif close(c_fc) and not close(c_fe):
        print("VERDICT: RUNTIME STATE — a fresh binding computes canonically; the "
              "engine's Weight/arena is corrupted between bind and use (§22.56 "
              "branch (b): dump the Weight struct + first bytes in the chain, diff).")
    elif close(c_fe) and not close(c_fc):
        print("VERDICT: KERNEL BUG — ops::linear reproduces the engine exactly at "
              "(n=1280,k=5120,t=16); the generic w8 path IS the drafter's behavior "
              "(§22.56 branch (a): w8_rowsplit_gemm_simt.cuh, k=5120 -> 5 slabs, "
              "odd full_slabs, 2-stage pipeline).")
    else:
        print("VERDICT: UNEXPECTED — fresh matches neither reference; the scratch TU "
              "itself deviates (check binding/upload before touching anything else).")


if __name__ == "__main__":
    main()
