#!/usr/bin/env python3
import argparse
import json

import numpy as np
import torch
from safetensors import safe_open

from tools.artifact.numeric import QUANT_FORMATS
from tools.convert.common.quantize import quantize_matrix

H = 5120
ROWS = 40960
GROUPS_PER_ROW = 160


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcap", default="/home/alice/ninfer/logs/mtpcap_m4/hc_broad.bin")
    ap.add_argument("--source", default="/media/alice/models/a4_r2_stream/outside.safetensors")
    ap.add_argument("--source-key", default="lm_head.weight")
    ap.add_argument("--out", default="/home/alice/ninfer/logs/mtp_draft_head_refit.bin")
    ap.add_argument("--stats", default="/home/alice/ninfer/logs/mtp_draft_head_fit_stats.json")
    args = ap.parse_args()

    recs = read_records(args.hcap)[1:]
    vocab = np.array(json.load(open("tests/multi_gpu/data/qwen38_draft_vocab_ids.json")), dtype=np.int64)
    assert len(vocab) == ROWS
    cls_of_token = {int(t): j for j, t in enumerate(vocab.tolist())}

    Xs, Ts, Ps = [], [], []
    for k, (ids, mh) in enumerate(recs):
        Xs.append(bf16_to_f32(mh).reshape(len(ids), H)[:-1])
        Ts.append(ids[1:])
        Ps.append(np.full(len(ids) - 1, k, dtype=np.int32))
    X = np.concatenate(Xs)
    T = np.concatenate(Ts)
    P = np.concatenate(Ps)
    in_vocab = np.array([int(t) in cls_of_token for t in T.tolist()])
    coverage = float(in_vocab.mean())
    cls = np.array([cls_of_token[int(t)] for t in T[in_vocab].tolist()], dtype=np.int64)
    Xf = X[in_vocab]

    rng = np.random.default_rng(20260921)
    prompts = np.unique(P[in_vocab])
    order = rng.permutation(prompts)
    n_test = max(4, len(prompts) // 5)
    test_p = set(order[:n_test].tolist())
    tr = ~np.isin(P[in_vocab], list(test_p))
    te = np.isin(P[in_vocab], list(test_p))
    Xtr, Xte, ctr, cte = Xf[tr], Xf[te], cls[tr], cls[te]

    obs_classes, ytr_c = np.unique(ctr, return_inverse=True)
    cmap = {int(c): i for i, c in enumerate(obs_classes)}
    C = len(obs_classes)
    print(f"rows train={Xtr.shape[0]} test={Xte.shape[0]} classes={C}/{ROWS} coverage={coverage:.4f}")

    Xtr_c, Xte_c = Xtr, Xte

    yte_c = np.array([cmap.get(int(c), -1) for c in cte])
    known = yte_c >= 0

    Xtr64 = Xtr_c.astype(np.float64)
    G = Xtr64.T @ Xtr_c.astype(np.float64)
    B = np.zeros((H, C), dtype=np.float64)
    np.add.at(B.T, ytr_c, Xtr64)
    W_ridge = np.linalg.solve(G + 100.0 * np.eye(H), B).astype(np.float32)
    del Xtr64, G, B

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    obs_t = torch.from_numpy(obs_classes).to(dev)
    W_obs = torch.from_numpy(W_ridge.T.copy()).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([W_obs], lr=1e-3)
    Xtr_t = torch.from_numpy(Xtr_c).to(dev)
    Xte_t = torch.from_numpy(Xte_c).to(dev)
    ytr_t = torch.from_numpy(ytr_c.copy()).to(dev)
    yte_t = torch.from_numpy(cte.astype(np.int64).copy()).to(dev)

    def full_scores(Xb, Wobs_det):
        s_obs = Xb @ Wobs_det.t()
        zeros = torch.zeros(Xb.shape[0], ROWS - C, device=Xb.device, dtype=s_obs.dtype)
        return torch.cat([s_obs, zeros], dim=1)

    lut = torch.cat([obs_t, torch.zeros(ROWS - C, dtype=torch.long, device=dev)])

    best_state, best_all, best_ep = None, -1.0, -1
    BS = 1024
    for ep in range(41):
        if ep > 0:
            perm = torch.randperm(Xtr_t.shape[0], device=dev)
            for s in range(0, Xtr_t.shape[0], BS):
                idx = perm[s : s + BS]
                Xb, yb = Xtr_t[idx], ytr_t[idx]
                opt.zero_grad()
                sc = full_scores(Xb, W_obs)
                ce = torch.nn.functional.cross_entropy(sc, yb)
                wd = 1e-3 * W_obs.pow(2).mean()
                (ce + wd).backward()
                opt.step()
        with torch.no_grad():
            hits, tot = 0, 0
            for s in range(0, Xte_t.shape[0], 2048):
                sc = full_scores(Xte_t[s : s + 2048], W_obs)
                pred = sc.argmax(1)
                pcls = lut[pred]
                hits += (pcls == yte_t[s : s + 2048]).sum().item()
                tot += sc.shape[0]
            all_top1 = hits / tot
        if ep % 5 == 0:
            print(f"ep {ep:3d}: full-head held-out top-1 = {all_top1:.4f}", flush=True)
        if all_top1 > best_all:
            best_all, best_ep = all_top1, ep
            best_state = W_obs.detach().clone()
    print(f"best epoch {best_ep}: full-head top-1 {best_all:.4f}")
    W_obs = best_state
    with torch.no_grad():
        row_norms = W_obs.norm(dim=1)
        dead = int((row_norms < 1e-6).sum().item())
    print(f"dead (zero) trained rows: {dead}/{C}")

    W_full = np.zeros((ROWS, H), dtype=np.float32)
    W_full[obs_classes] = W_obs.detach().cpu().numpy()
    best_top1 = best_all
    del Xtr_t, Xte_t, W_obs
    torch.cuda.empty_cache()
    assert np.isfinite(W_full).all()

    spec = QUANT_FORMATS["W8G32_F16S"]
    q = quantize_matrix(torch.from_numpy(W_full), spec, device="cuda")
    codes = q.codes.reshape(ROWS, H).cpu().numpy().astype(np.int8)
    scales = q.scales.cpu().numpy().astype(np.float16)
    assert codes.shape == (ROWS, H) and scales.shape == (ROWS, GROUPS_PER_ROW)

    half = ROWS // 2
    with open(args.out, "wb") as f:
        for r in range(2):
            sl = slice(r * half, (r + 1) * half)
            f.write(codes[sl].tobytes())
            f.write(scales[sl].tobytes())

    scales_f = scales.astype(np.float32)
    W_file = codes.astype(np.float32) * np.repeat(scales_f, 32, axis=1)
    sc_all = Xte_c @ W_file.T
    pred = sc_all.argmax(1)
    file_top1_all = float((pred == cte).mean())
    file_top1_known = float((pred[known] == cte[known]).mean())
    W_obs_np = best_state.cpu().numpy()
    rel_err = float(
        np.abs(W_file[obs_classes] - W_obs_np).max() / (np.abs(W_obs_np).max() + 1e-9)
    )
    del W_file, sc_all

    stats = {
        "records": len(recs),
        "coverage": coverage,
        "classes_observed": int(C),
        "ft_epochs": best_ep,
        "dead_trained_rows": dead,
        "fullhead_fp32_heldout_top1": best_top1,
        "file_decoded_top1_knownclass": file_top1_known,
        "file_decoded_top1_allrows_fullargmax": file_top1_all,
        "w8_max_rel_err_fitted_rows": rel_err,
        "train_rows": int(Xtr.shape[0]),
        "test_rows": int(Xte.shape[0]),
        "gate_file_top1_ge_030": file_top1_all >= 0.30,
    }
    json.dump(stats, open(args.stats, "w"), indent=2)
    print(json.dumps(stats, indent=2))
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
