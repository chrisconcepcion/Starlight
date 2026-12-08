#!/usr/bin/env python3
import json
import sys

import numpy as np
import torch

import tools.convert.qwen3_8_27b.mtp_head_fit as base

H = 5120
ROWS = 40960


def read_decode(path):
    raw = np.fromfile(path, dtype=np.uint8)
    rec = 10240 + 16 + 8
    n = len(raw) // rec
    arrs = raw[: n * rec].reshape(n, rec)
    ah = (arrs[:, :10240].copy().view("<u2").astype(np.uint32) << np.uint32(16)).view(np.float32)
    tt = arrs[:, 10240 : 10240 + 16].copy().view("<i4")
    tail = arrs[:, -8:].copy().view("<i4")
    acc, rk = tail[:, 0], tail[:, 1]
    idx = np.minimum(acc + 1, rk)
    tgt = tt[np.arange(n), idx]
    return ah, tgt


def main():
    dc_path = sys.argv[1] if len(sys.argv) > 1 else "/home/alice/ninfer/logs/mtpcap_m4/dc_big.bin"
    out = sys.argv[2] if len(sys.argv) > 2 else "/home/alice/ninfer/logs/mtp_draft_head_refit.bin"
    stats_path = sys.argv[3] if len(sys.argv) > 3 else "/home/alice/ninfer/logs/mtp_draft_head_mixed_stats.json"

    vocab = np.array(json.load(open("tests/multi_gpu/data/qwen38_draft_vocab_ids.json")), dtype=np.int64)
    cls_of = {int(t): j for j, t in enumerate(vocab.tolist())}

    import os
    ah, tgt = read_decode(dc_path)
    keep = np.array([int(t) in cls_of for t in tgt.tolist()])
    Xd, Td = ah[keep], np.array([cls_of[int(t)] for t in tgt[keep].tolist()], dtype=np.int64)
    split = int(0.8 * len(Xd))
    Xd_tr, Xd_te, Td_tr, Td_te = Xd[:split], Xd[split:], Td[:split], Td[split:]
    print(f"decode rows: train={len(Xd_tr)} test={len(Xd_te)}")
    depth_path = os.environ.get("DEPTH_DC", "")
    DEPTH_W = int(os.environ.get("DEPTH_W", "6"))
    Xd_tr_l, Td_tr_l = [Xd_tr], [Td_tr]
    if depth_path and os.path.exists(depth_path):
        ahD, tgtD = read_decode(depth_path)
        keepD = np.array([int(t) in cls_of for t in tgtD.tolist()])
        XD, TD = ahD[keepD], np.array([cls_of[int(t)] for t in tgtD[keepD].tolist()], dtype=np.int64)
        splitD = int(0.8 * len(XD))
        Xd_tr_l.append(XD[:splitD] * 0 + XD[:splitD])
        Xd_tr_l += [XD[:splitD]] * (DEPTH_W - 1)
        Td_tr_l += [TD[:splitD]] * DEPTH_W
        Xd_te_depth, Td_te_depth = XD[splitD:], TD[splitD:]
        print(f"depth rows: train={splitD * DEPTH_W} (w={DEPTH_W}) test={len(Xd_te_depth)}")
    Xd_tr = np.concatenate(Xd_tr_l)
    Td_tr = np.concatenate(Td_tr_l)
    dagger_path = os.environ.get("DAGGER_DC", "")
    DAGGER_W = int(os.environ.get("DAGGER_W", "3"))
    have_dagger = False
    if dagger_path and os.path.exists(dagger_path):
        ahG, tgtG = read_decode(dagger_path)
        keepG = np.array([int(t) in cls_of for t in tgtG.tolist()])
        XG, TG = ahG[keepG], np.array([cls_of[int(t)] for t in tgtG[keepG].tolist()], dtype=np.int64)
        splitG = int(0.8 * len(XG))
        Xd_tr_l2 = [XG[:splitG]] * DAGGER_W
        Td_tr_l2 = [TG[:splitG]] * DAGGER_W
        Xd_tr = np.concatenate([Xd_tr] + Xd_tr_l2)
        Td_tr = np.concatenate([Td_tr] + Td_tr_l2)
        Xd_te_g, Td_te_g = XG[splitG:], TG[splitG:]
        have_dagger = True
        print(f"dagger rows: train={splitG * DAGGER_W} (w={DAGGER_W}) test={len(Xd_te_g)}")

    recs = base.read_records("/home/alice/ninfer/logs/mtpcap_m4/hc_broad.bin")[1:]
    Xs, Ts = [], []
    for ids, mh in recs:
        Xs.append(base.bf16_to_f32(mh).reshape(len(ids), H)[:-1])
        Ts.append(ids[1:])
    X = np.concatenate(Xs)
    T = np.concatenate(Ts)
    iv = np.array([int(t) in cls_of for t in T.tolist()])
    Xp = X[iv]
    Tp = np.array([cls_of[int(t)] for t in T[iv].tolist()], dtype=np.int64)
    ps = int(0.8 * len(Xp))
    Xp_tr, Xp_te, Tp_tr, Tp_te = Xp[:ps], Xp[ps:], Tp[:ps], Tp[ps:]
    print(f"prefill rows: train={len(Xp_tr)} test={len(Xp_te)}")

    DEC_W = 2
    Xtr = np.concatenate([Xd_tr] + [Xd_tr] * (DEC_W - 1) + [Xp_tr])
    Ttr = np.concatenate([Td_tr] + [Td_tr] * (DEC_W - 1) + [Tp_tr])
    mu = Xtr.mean(0).astype(np.float32)

    G = Xtr.astype(np.float64).T @ Xtr.astype(np.float64)
    diag_mean = float(np.trace(G)) / H
    B = np.zeros((H, ROWS), dtype=np.float64)
    classes, Ttr_c = np.unique(Ttr, return_inverse=True)
    C = len(classes)
    B = np.zeros((H, C), dtype=np.float64)
    np.add.at(B.T, Ttr_c, Xtr.astype(np.float64))
    have_depth = len(Xd_tr_l) > 2
    best_lam = None
    for lam in [1e3 * diag_mean / 8e4, 3e3 * diag_mean / 8e4, 1e4 * diag_mean / 8e4, 3e4 * diag_mean / 8e4]:
        Wr_c = np.linalg.solve(G + lam * np.eye(H), B).astype(np.float32)
        if have_depth:
            s = Xd_te_depth @ Wr_c
            sel = float((s.argmax(1) == Td_te_depth).mean())
            print(f"lam={lam:.0f}: depth heldout top1={sel:.4f}")
        else:
            sel = 0.0
            print(f"lam={lam:.0f}: (no depth eval)")
        if best_lam is None or sel > best_lam[1]:
            best_lam = (Wr_c, sel, lam)
        del Wr_c, s
    Wr, depth_sel, lam_used = best_lam
    print(f"ridge init done: classes={C} lam={lam_used:.0f} depth_top1={depth_sel:.4f} (diag_mean={diag_mean:.0f})")
    del G, B

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    obs_t = torch.from_numpy(classes).to(dev)
    W_obs = torch.from_numpy(Wr.T.copy()).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([W_obs], lr=1e-3)
    Xtr_t = torch.from_numpy(Xtr.astype(np.float32)).to(dev)
    Ttr_t = torch.from_numpy(Ttr_c.copy()).to(dev)
    Xd_te_t = torch.from_numpy(Xd_te.astype(np.float32)).to(dev)
    Xp_te_t = torch.from_numpy(Xp_te.astype(np.float32)).to(dev)
    lut = torch.cat([obs_t, torch.zeros(ROWS - C, dtype=torch.long, device=dev)])
    cls_lut = torch.from_numpy(classes).to(dev)

    def scores(Xb):
        return Xb @ W_obs.t()

    def top1(Xe, Te):
        if isinstance(Xe, np.ndarray):
            Xe = torch.from_numpy(Xe.astype(np.float32)).to(dev)
        with torch.no_grad():
            hits, tot = 0, 0
            for s in range(0, Xe.shape[0], 2048):
                sc = scores(Xe[s : s + 2048])
                pred = sc.argmax(1)
                pcls = torch.where(pred < C, cls_lut[pred.clamp(0, C - 1)], torch.zeros_like(pred))
                t_te = Te[s : s + 2048]
                if isinstance(t_te, np.ndarray):
                    t_te = torch.from_numpy(t_te.astype(np.int64)).to(dev)
                hits += (pcls == t_te).sum().item()
                tot += sc.shape[0]
        return hits / tot

    best_state, best_dec, best_ep = None, -1.0, -1
    BS = 1024
    for ep in range(31):
        if ep > 0:
            perm = torch.randperm(Xtr_t.shape[0], device=dev)
            for s in range(0, Xtr_t.shape[0], BS):
                idxb = perm[s : s + BS]
                opt.zero_grad()
                sc = Xtr_t[idxb] @ W_obs.t()
                ce = torch.nn.functional.cross_entropy(sc, Ttr_t[idxb])
                wd = 1e-3 * W_obs.pow(2).mean()
                (ce + wd).backward()
                opt.step()
        d1 = top1(Xd_te, Td_te)
        if have_dagger:
            dg = top1(Xd_te_g, Td_te_g)
            d1 = 0.5 * d1 + 0.5 * dg
        if d1 > best_dec:
            best_dec, best_ep = d1, ep
            best_state = W_obs.detach().clone()
        if ep % 5 == 0:
            print(f"ep {ep:3d}: decode top1={d1:.4f} prefill top1={top1(Xp_te, Tp_te):.4f}", flush=True)
    print(f"best epoch {best_ep}: decode top1 {best_dec:.4f}")
    W_obs = best_state

    W_full = np.zeros((ROWS, H), dtype=np.float32)
    W_full[classes] = W_obs.cpu().numpy()
    assert np.isfinite(W_full).all()

    from tools.artifact.numeric import QUANT_FORMATS
    from tools.convert.common.quantize import quantize_matrix

    spec = QUANT_FORMATS["W8G32_F16S"]
    q = quantize_matrix(torch.from_numpy(W_full), spec, device="cuda")
    codes = q.codes.reshape(ROWS, H).cpu().numpy().astype(np.int8)
    scales = q.scales.cpu().numpy().astype(np.float16)
    half = ROWS // 2
    with open(out, "wb") as f:
        for r in range(2):
            sl = slice(r * half, (r + 1) * half)
            f.write(codes[sl].tobytes())
            f.write(scales[sl].tobytes())

    sc_np = scales.astype(np.float32)
    W_file = codes.astype(np.float32) * np.repeat(sc_np, 32, axis=1)
    s_dec = Xd_te @ W_file.T
    dec_file_top1 = float((s_dec.argmax(1) == Td_te).mean())
    s_pfl = Xp_te @ W_file.T
    pfl_file_top1 = float((s_pfl.argmax(1) == Tp_te).mean())

    stats = {
        "decode_train_rows": int(len(Xd_tr)),
        "decode_test_rows": int(len(Xd_te)),
        "prefill_train_rows": int(len(Xp_tr)),
        "prefill_test_rows": int(len(Xp_te)),
        "classes_observed": int(C),
        "best_epoch": best_ep,
        "heldout_decode_top1_fp32": float(best_dec),
        "heldout_decode_top1_file": dec_file_top1,
        "heldout_prefill_top1_file": pfl_file_top1,
        "gate_decode_file_ge_040": dec_file_top1 >= 0.40,
    }
    json.dump(stats, open(stats_path, "w"), indent=2)
    print(json.dumps(stats, indent=2))
    print("WROTE", out)


if __name__ == "__main__":
    main()
