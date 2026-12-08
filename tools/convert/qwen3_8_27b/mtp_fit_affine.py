#!/usr/bin/env python3
import json
import sys

import numpy as np

HIDDEN = 5120
TIER_BIN = sys.argv[1] if len(sys.argv) > 1 else "/home/alice/ninfer/logs/mtpcap_m4/ph_tier.bin"
RECIPE_BIN = sys.argv[2] if len(sys.argv) > 2 else "/home/alice/ninfer/logs/mtpcap_m4/ph_recipe.bin"
LENS_TIER = sys.argv[3] if len(sys.argv) > 3 else "/home/alice/ninfer/logs/mtpcap_m4/lens_tier.txt"
LENS_RECIPE = sys.argv[4] if len(sys.argv) > 4 else "/home/alice/ninfer/logs/mtpcap_m4/lens_recipe.txt"
OUT_BIN = sys.argv[5] if len(sys.argv) > 5 else "/home/alice/ninfer/logs/mtp_input_affine.bin"
OUT_JSON = sys.argv[6] if len(sys.argv) > 6 else "/home/alice/ninfer/logs/mtp_input_affine_stats.json"


def read_records(path):
    recs = []
    with open(path, "rb") as f:
        while True:
            head = f.read(4)
            if len(head) < 4:
                break
            (n,) = np.frombuffer(head, dtype="<i4")
            plane = np.frombuffer(f.read(n * HIDDEN * 2), dtype="<u2")
            recs.append((n, plane.astype(np.uint16)))
    return recs


def main():
    tier_recs = read_records(TIER_BIN)
    recipe_recs = read_records(RECIPE_BIN)
    lens_t = [int(x) for x in open(LENS_TIER)]
    lens_r = [int(x) for x in open(LENS_RECIPE)]
    assert len(tier_recs) == len(recipe_recs), (len(tier_recs), len(recipe_recs))
    assert [n for n, _ in tier_recs] == [n for n, _ in recipe_recs], "record lens differ"
    assert lens_t == lens_r, "prompt token lens differ"

    def load_offsets(path):
        out = []
        for line in open(path):
            a, b, pt = line.split()
            out.append((int(a), int(b), int(pt)))
        return out

    offs = load_offsets(LENS_TIER.replace("lens_", "off_"))
    offs_r = load_offsets(LENS_RECIPE.replace("lens_", "off_"))
    assert offs == offs_r, "driver offsets differ between artifacts"
    byte_starts, pos = [], 0
    for (n, _) in tier_recs:
        byte_starts.append(pos)
        pos += 4 + n * HIDDEN * 2
    assert pos == offs[-1][1], "offset table does not cover the stream"

    prompt_groups, rec_idx = [], 0
    while rec_idx < len(byte_starts) and byte_starts[rec_idx] < offs[0][0]:
        rec_idx += 1
    assert rec_idx > 0, "expected warmup records at stream head"
    for (a, b, _pt) in offs:
        start_idx = rec_idx
        while rec_idx < len(byte_starts) and byte_starts[rec_idx] < b:
            assert byte_starts[rec_idx] >= a, "record straddles request boundary"
            rec_idx += 1
        prompt_groups.append(list(range(start_idx, rec_idx)))
    assert rec_idx == len(tier_recs), "leftover records"

    def bf16_to_f32(u16):
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).reshape(-1, HIDDEN)

    Y = bf16_to_f32(np.concatenate([tier_recs[i][1] for g in prompt_groups for i in g]))
    X = bf16_to_f32(np.concatenate([recipe_recs[i][1] for g in prompt_groups for i in g]))

    rows_per_prompt, row0 = [], 0
    for g in prompt_groups:
        nrows = sum(tier_recs[i][0] for i in g)
        rows_per_prompt.append((row0, row0 + nrows))
        row0 += nrows

    rng = np.random.default_rng(20260921)
    order = rng.permutation(len(lens_t))
    n_test = max(4, len(lens_t) // 5)
    test_idx = set(order[:n_test].tolist())
    train_rows = np.concatenate([np.arange(s, e) for i, (s, e) in enumerate(rows_per_prompt)
                                 if i not in test_idx])
    test_rows = np.concatenate([np.arange(s, e) for i, (s, e) in enumerate(rows_per_prompt)
                                if i in test_idx])

    xtr, ytr = X[train_rows].astype(np.float64), Y[train_rows].astype(np.float64)
    xte, yte = X[test_rows].astype(np.float64), Y[test_rows].astype(np.float64)

    n = xtr.shape[0]
    mx, my = xtr.mean(0), ytr.mean(0)
    sxx = (xtr * xtr).sum(0) - n * mx * mx + 1e-6
    sxy = (xtr * ytr).sum(0) - n * mx * my
    a = sxy / sxx
    b = my - a * mx
    bad = ~np.isfinite(a) | ~np.isfinite(b) | (np.abs(a) > 1e3)
    a[bad], b[bad] = 1.0, 0.0

    def cosines(A, BB, Xs, Ys):
        P = Xs * A[None, :] + BB[None, :]
        num = (P * Ys).sum(1)
        den = np.linalg.norm(P, axis=1) * np.linalg.norm(Ys, axis=1)
        return num / np.maximum(den, 1e-30)

    ones = np.ones_like(a), np.zeros_like(b)
    cos_ident = cosines(ones[0], ones[1], xte, yte)
    cos_scale = cosines(a, np.zeros_like(b), xte, yte)
    cos_aff = cosines(a, b, xte, yte)

    stats = {
        "records": len(tier_recs),
        "prompts": len(lens_t),
        "rows_total": int(X.shape[0]),
        "rows_train": int(train_rows.size),
        "rows_test": int(test_rows.size),
        "heldout_cos_uncorrected": float(cos_ident.mean()),
        "heldout_cos_scale_only": float(cos_scale.mean()),
        "heldout_cos_affine": float(cos_aff.mean()),
        "clamped_dims": int(bad.sum()),
        "a_quantiles": [float(np.quantile(a, q)) for q in (0.01, 0.25, 0.5, 0.75, 0.99)],
        "b_quantiles": [float(np.quantile(b, q)) for q in (0.01, 0.25, 0.5, 0.75, 0.99)],
    }
    gates = {
        "G1_uncorrected_near_014": abs(stats["heldout_cos_uncorrected"] - 0.14) < 0.08,
        "G2_affine_ge_030": stats["heldout_cos_affine"] >= 0.30,
        "G3_intercept_load_bearing": stats["heldout_cos_affine"] - stats["heldout_cos_scale_only"] >= 0.05,
    }
    stats["gates"] = gates
    with open(OUT_JSON, "w") as f:
        json.dump(stats, f, indent=2)
    with open(OUT_BIN, "wb") as f:
        f.write(a.astype("<f4").tobytes())
        f.write(b.astype("<f4").tobytes())
    print(json.dumps(stats, indent=2))
    print("WROTE", OUT_BIN)


if __name__ == "__main__":
    main()
