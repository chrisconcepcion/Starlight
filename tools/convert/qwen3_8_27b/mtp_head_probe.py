#!/usr/bin/env python3
import json
import sys

import numpy as np

H = 5120
HCAP = sys.argv[1] if len(sys.argv) > 1 else "/home/alice/ninfer/logs/mtpcap_m4/hc_recipe.bin"
VOCAB_JSON = sys.argv[2] if len(sys.argv) > 2 else "tests/multi_gpu/data/qwen38_draft_vocab_ids.json"
OUT_JSON = sys.argv[3] if len(sys.argv) > 3 else "/home/alice/ninfer/logs/mtp_head_probe_stats.json"


def read_records(path):
    recs = []
    with open(path, "rb") as f:
        while True:
            head = f.read(4)
            if len(head) < 4:
                break
            (n,) = np.frombuffer(head, dtype="<i4")
            ids = np.frombuffer(f.read(n * 4), dtype="<i4").copy()
            mh = np.frombuffer(f.read(n * H * 2), dtype="<u2").copy()
            recs.append((ids, mh))
    return recs


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def main():
    recs = read_records(HCAP)[1:]
    vocab = np.array(json.load(open(VOCAB_JSON)), dtype=np.int64)
    vocab_set = set(vocab.tolist())

    ids_all, X_all, tgt_all, prompt_idx = [], [], [], []
    for k, (ids, mh) in enumerate(recs):
        X = bf16_to_f32(mh).reshape(len(ids), H)
        ids_all.append(ids)
        X_all.append(X)
        tgt_all.append(ids[1:])
        prompt_idx.append(np.full(len(ids) - 1, k, dtype=np.int32))
    X = np.concatenate([x[:-1] for x in X_all])
    T = np.concatenate(tgt_all)
    P = np.concatenate(prompt_idx)

    in_vocab = np.array([t in vocab_set for t in T.tolist()])
    coverage = float(in_vocab.mean())
    counts = np.bincount(T[T >= 0])
    majority = float(counts.max() / len(T))

    Xf, Tf, Pf = X[in_vocab], T[in_vocab], P[in_vocab]
    rng = np.random.default_rng(20260921)
    prompts = np.unique(Pf)
    order = rng.permutation(prompts)
    n_test = max(4, len(prompts) // 5)
    test_p = set(order[:n_test].tolist())
    tr, te = ~np.isin(Pf, list(test_p)), np.isin(Pf, list(test_p))
    Xtr, Xte = Xf[tr].astype(np.float32), Xf[te].astype(np.float32)
    ytr, yte = Tf[tr], Tf[te]

    classes, ytr_c = np.unique(ytr, return_inverse=True)
    cmap = {int(c): i for i, c in enumerate(classes)}
    C = len(classes)
    print(f"rows train={Xtr.shape[0]} test={Xte.shape[0]} classes={C} coverage={coverage:.4f}")

    mu = Xtr.mean(0)
    Xtr_c, Xte_c = Xtr - mu, Xte - mu
    G = (Xtr_c.T @ Xtr_c).astype(np.float64)
    results = {}
    for lam in [1.0, 10.0, 100.0, 1000.0]:
        B = np.zeros((H, C), dtype=np.float32)
        np.add.at(B.T, ytr_c, Xtr_c.astype(np.float32))
        W = np.linalg.solve(G + lam * np.eye(H), B.astype(np.float64)).astype(np.float32)
        scores = Xte_c @ W
        yte_c = np.array([cmap.get(int(t), -1) for t in yte])
        known = yte_c >= 0
        top1 = float((scores.argmax(1)[known] == yte_c[known]).mean())
        top1_all = float((scores.argmax(1) == np.maximum(yte_c, 0)).mean())
        results[f"lambda_{lam}"] = top1
        results[f"lambda_{lam}_allrows"] = top1_all
        print(f"lambda={lam:>7}: held-out top-1 = {top1:.4f} (all-rows {top1_all:.4f})")
        del W, scores, B

    freq = np.bincount(ytr_c, minlength=C).astype(np.float64)
    yte_c_u = np.array([cmap.get(int(t), -1) for t in yte])
    known_u = yte_c_u >= 0
    uni = float((yte_c_u[known_u] == freq.argmax()).mean())

    stats = {
        "records": len(recs),
        "positions_total": int(len(T)),
        "draft_vocab_size": int(len(vocab)),
        "coverage": coverage,
        "majority_class_rate": majority,
        "unigram_trainargmax_test_top1": uni,
        "ridge_heldout_top1": results,
        "classes_observed": int(C),
        "train_rows": int(Xtr.shape[0]),
        "test_rows": int(Xte.shape[0]),
    }
    best = max(v for k, v in results.items() if k.endswith(tuple(map(str, range(10)))) and "allrows" not in k)
    stats["gates"] = {
        "G_A_coverage_ge_060": coverage >= 0.60,
        "G_B_feasible_ge_030": best >= 0.30,
        "G_C_dead_lt_010": best < 0.10,
    }
    json.dump(stats, open(OUT_JSON, "w"), indent=2)
    print(json.dumps(stats["gates"], indent=2))
    print("WROTE", OUT_JSON)


if __name__ == "__main__":
    main()
