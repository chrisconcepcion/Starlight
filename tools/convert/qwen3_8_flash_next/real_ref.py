#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys
import time
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ggml_quants_ref as qr
import gguf_reader as gr
import numpy_mini_ref as nm

F32 = np.float32


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def roundf(v):
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def q81(x):
    xf = np.asarray(x, dtype=F32)
    b = xf.reshape(*xf.shape[:-1], -1, 32)
    amax = np.abs(b).max(-1, keepdims=True)
    d = amax / F32(127.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(d > 0, roundf(b / np.where(d > 0, d, F32(1.0))), F32(0.0))
    dh = d.astype(np.float16).astype(F32)
    return (dh.astype(np.float64) * q.astype(np.float64)).reshape(xf.shape)


class Weight:

    def __init__(self, arr, quant):
        self.arr = arr
        self.quant = quant

    def __call__(self, x, emulate=True):
        xin = q81(x) if (self.quant and emulate) else np.asarray(x, np.float64)
        return xin @ self.arr.T


class Gguf:

    def __init__(self, paths):
        self.paths = list(paths)
        self.maps, self.heads, self.index = [], [], {}
        for si, p in enumerate(self.paths):
            with open(p, "rb") as f:
                size = 8 << 20
                while True:
                    buf = f.read(size)
                    try:
                        h = gr.parse_header(buf)
                        break
                    except (EOFError, ValueError):
                        f.seek(0)
                        size *= 2
                        if size > (1 << 30):
                            raise
            self.heads.append(h)
            self.maps.append(np.memmap(p, dtype=np.uint8, mode="r"))
            for t in h["tensors"]:
                self.index[t.name] = (si, t)
        self.meta = self.heads[0]["meta"]

    def has(self, name):
        return name in self.index

    def info(self, name):
        si, t = self.index[name]
        return t.type_name, list(reversed(t.dims))

    def raw(self, name, start_row=0, rows=None):
        si, t = self.index[name]
        rb = t.row_bytes()
        n_rows = t.n_elements // t.dims[0]
        rows = n_rows - start_row if rows is None else rows
        base = self.heads[si]["data_start"] + t.offset + start_row * rb
        return np.asarray(self.maps[si][base:base + rows * rb])

    def decode(self, name, start_row=0, rows=None):
        si, t = self.index[name]
        n_rows = t.n_elements // t.dims[0]
        rows = n_rows - start_row if rows is None else rows
        raw = self.raw(name, start_row, rows)
        flat = qr.dequantize(t.type_name, raw.tobytes(), rows * t.dims[0])
        return flat.reshape(rows, t.dims[0])

    def matrix(self, name):
        tn, shape = self.info(name)
        quant = tn not in ("F32", "F16", "BF16")
        return Weight(self.decode(name).astype(np.float64).reshape(shape), quant)

    def vector(self, name):
        return self.decode(name).astype(np.float64).reshape(-1)


def rmsnorm_g(x, scale, eps, group):
    t = x.reshape(*x.shape[:-1], -1, group)
    y = t / np.sqrt((t * t).mean(-1, keepdims=True) + eps)
    return y.reshape(x.shape) * scale


def hc_mix(x, scale, down, up, inject, D, HC, eps, combine=True):
    T = x.shape[0]
    n = rmsnorm_g(x, scale, eps, D)
    a = silu(down(n) / HC)
    g = sigmoid(up(a))
    mixed = (g.reshape(T, HC, D) * n.reshape(T, HC, D)).mean(axis=1)
    if not combine:
        return mixed, None
    return mixed, 2.0 * sigmoid(inject(n) / HC)


def gdn_block(h, P, state=None):
    T = h.shape[0]
    Hk, Hv, dk, dv, K = P["Hk"], P["Hv"], P["dk"], P["dv"], P["K"]
    key_dim, val_dim = Hk * dk, Hv * dv
    em = P.get("emulate", True)
    qkv = P["qkv"](h, em)
    z = P["z"](h, em)
    b = P["b"](h, em)
    a = P["a"](h, em)
    conv_dim = qkv.shape[1]
    if state is None:
        conv_state = np.zeros((conv_dim, K - 1))
        S = np.zeros((Hv, dk, dv))
    else:
        conv_state, S = state
        S = S.copy()
    xs = np.concatenate([conv_state, qkv.T], axis=1)
    cw = P["conv_w"]
    conv = np.zeros((conv_dim, T))
    for k in range(K):
        conv += cw[:, k:k + 1] * xs[:, k:k + T]
    new_conv_state = xs[:, T:]
    mixed = silu(conv).T
    q = mixed[:, :key_dim].reshape(T, Hk, dk)
    k = mixed[:, key_dim:2 * key_dim].reshape(T, Hk, dk)
    v = mixed[:, 2 * key_dim:].reshape(T, Hv, dv)
    beta = sigmoid(b)
    g = P["A"][None, :] * softplus(a + P["dt_bias"][None, :])
    rep = Hv // Hk
    if P.get("pair", "interleave") == "modulo":
        q = np.tile(q, (1, rep, 1))
        k = np.tile(k, (1, rep, 1))
    else:
        q = np.repeat(q, rep, axis=1)
        k = np.repeat(k, rep, axis=1)
    eps_l2 = 1e-6
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + eps_l2)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + eps_l2)
    q = q * (1.0 / math.sqrt(dk))
    out = np.zeros((T, Hv, dv))
    for t in range(T):
        S = S * np.exp(g[t])[:, None, None]
        kv_mem = (S * k[t][:, :, None]).sum(axis=1)
        delta = (v[t] - kv_mem) * beta[t][:, None]
        S = S + k[t][:, :, None] * delta[:, None, :]
        out[t] = (S * q[t][:, :, None]).sum(axis=1)
    zz = z.reshape(T, Hv, dv)
    var = (out * out).mean(-1, keepdims=True)
    normed = out / np.sqrt(var + P["eps"]) * P["norm_w"][None, None, :]
    act = sigmoid if P["gate_act"] == "sigmoid" else silu
    y = (normed * act(zz)).reshape(T, val_dim)
    if "_trace" in P:
        P["_trace"]["mixer_pre"] = y.astype(F32)
    return P["out"](y, em), (new_conv_state, S)


def rope_tables(positions, rd, theta):
    inv = 1.0 / (theta ** (np.arange(0, rd, 2) / rd))
    f = np.asarray(positions, np.float64)[:, None] * inv[None, :]
    return np.concatenate([np.cos(f), np.cos(f)], -1), np.concatenate([np.sin(f), np.sin(f)], -1)


def rot_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], -1)


def apply_rope(x, cos, sin):
    rd = cos.shape[-1]
    return np.concatenate([x[..., :rd] * cos + rot_half(x[..., :rd]) * sin, x[..., rd:]], -1)


def qsa_block(h, P, mask, positions):
    T = h.shape[0]
    H, KV, hd, rd = P["H"], P["KV"], P["hd"], P["rd"]
    em = P.get("emulate", True)
    qg = P["q"](h, em).reshape(T, H, 2 * hd)
    query, gate = qg[..., :hd], qg[..., hd:].reshape(T, H * hd)
    query = rmsnorm_g(query, P["q_scale"], P["eps"], hd)
    key = rmsnorm_g(P["k"](h, em).reshape(T, KV, hd), P["k_scale"], P["eps"], hd)
    val = P["v"](h, em).reshape(T, KV, hd)
    cos, sin = rope_tables(positions, rd, P["theta"])
    query = apply_rope(query, cos[:, None, :], sin[:, None, :])
    key = apply_rope(key, cos[:, None, :], sin[:, None, :])
    out = np.zeros((T, H, hd))
    for hh in range(H):
        kv = hh // (H // KV)
        s = query[:, hh, :] @ key[:, kv, :].T / math.sqrt(hd)
        s = np.where(mask, s, -np.inf)
        s = s - s.max(-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(-1, keepdims=True)
        out[:, hh, :] = p @ val[:, kv, :]
    o = out.reshape(T, H * hd) * sigmoid(gate)
    if "_trace" in P:
        P["_trace"]["mixer_pre"] = o.astype(F32)
    return P["o"](o, em)


def selftest(data_dir, tol=2e-5):
    d = nm.Data(data_dir)
    c = d.c
    ids = d.g("input_ids")[0]
    n_layers = len(d.layer_types)
    bad = 0
    for i in range(n_layers):
        if d.layer_types[i] != "linear_attention":
            continue
        p = "model.layers.%d.linear_attn" % i
        W = lambda n: Weight(d.w(p + "." + n + ".weight"), False)
        P = dict(Hk=c["linear_num_key_heads"], Hv=c["linear_num_value_heads"], dk=c["linear_key_head_dim"], dv=c["linear_value_head_dim"],
                 K=c["linear_conv_kernel_dim"], qkv=W("in_proj_qkv"), z=W("in_proj_z"), b=W("in_proj_b"), a=W("in_proj_a"), out=W("out_proj"),
                 conv_w=d.w(p + ".conv1d.weight")[:, 0, :], dt_bias=d.w(p + ".dt_bias"), A=-np.exp(d.w(p + ".A_log")),
                 norm_w=d.w(p + ".norm.weight"), eps=c["rms_norm_eps"], gate_act="silu" if c.get("output_gate_type") in (None, "silu") else "sigmoid",
                 emulate=False)
        h = d.g("L%d.attn_hc.0" % i)[0]
        y, _ = gdn_block(h, P)
        ref = d.g("L%d.mixer" % i)[0]
        err = float(np.abs(y - ref).max() / (np.abs(ref).max() + 1e-12))
        ok = err <= tol
        bad += not ok
        print("  GDN layer %d vs HF mixer golden: max rel err %.3g %s" % (i, err, "OK" if ok else "FAIL"))
        y1, st = gdn_block(h[:3], P)
        y2, _ = gdn_block(h[3:6], P, st)
        err2 = float(np.abs(np.concatenate([y1, y2]) - y[:6]).max() / (np.abs(y).max() + 1e-12))
        ok2 = err2 <= 1e-12
        bad += not ok2
        print("  GDN layer %d chunked(3+3) == full: %.3g %s" % (i, err2, "OK" if ok2 else "FAIL"))
        for tag, mod in (("silu_instead_of_sigmoid_a_gate_flip", lambda Q: Q.update(gate_act="sigmoid" if Q["gate_act"] == "silu" else "silu")),
                         ("no_qk_l2_scale", None),
                         ("A_positive", lambda Q: Q.update(A=-Q["A"]))):
            if mod is None:
                continue
            Q = dict(P)
            mod(Q)
            yb, _ = gdn_block(h, Q)
            e = float(np.abs(yb - ref).max() / (np.abs(ref).max() + 1e-12))
            caught = e > 1e-3
            bad += not caught
            print("    RED %-38s %s (err %.3g)" % (tag, "caught" if caught else "NOT CAUGHT", e))
    print("selftest:", "FAIL (%d)" % bad if bad else "PASS")
    return 1 if bad else 0


class Real:
    def __init__(self, paths, emulate=True, verbose=True):
        self.g = Gguf(paths)
        m = self.g.meta
        A = "qwen4exp."
        self.D = m[A + "embedding_length"]
        self.L = m[A + "block_count"]
        self.HC = m[A + "hyper_connection.count"]
        self.rank = m[A + "hyper_connection.low_rank"]
        self.eps = float(m[A + "attention.layer_norm_rms_epsilon"])
        self.H, self.KV = m[A + "attention.head_count"], m[A + "attention.head_count_kv"]
        self.hd = m[A + "attention.key_length"]
        self.rd = m[A + "rope.dimension_count"]
        self.theta = float(m[A + "rope.freq_base"])
        self.NE, self.K = m[A + "expert_count"], m[A + "expert_used_count"]
        self.FF = m[A + "expert_feed_forward_length"]
        self.ssm = dict(K=m[A + "ssm.conv_kernel"], dk=m[A + "ssm.state_size"], Hk=m[A + "ssm.group_count"], Hv=m[A + "ssm.time_step_rank"])
        self.ssm["dv"] = m[A + "ssm.inner_size"] // self.ssm["Hv"]
        self.interval = m[A + "full_attention_interval"]
        self.ple_layers = list(m[A + "ple.layers"])
        self.emulate = emulate
        self.verbose = verbose
        self.eos = m[A + "ple.eos_token_id"]
        self.cache = OrderedDict()
        self.norm_modes = {}

    def log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def is_qsa(self, i):
        return (i + 1) % self.interval == 0

    def norm_scale(self, name):
        w = self.g.vector(name)
        mean = float(w.mean())
        baked = abs(mean - 1.0) < abs(mean)
        fam = name.split(".")[-2] if name.startswith("blk.") else name
        key = (fam, baked)
        if key not in self.norm_modes:
            self.norm_modes[key] = (name, mean)
            self.log("  norm %-28s mean %.4f -> %s" % (name, mean, "scale = w (the +1 is baked)" if baked else "scale = 1 + w"))
        return w if baked else 1.0 + w

    def mat(self, name):
        if name not in self.cache:
            self.cache[name] = self.g.matrix(name)
            while len(self.cache) > 6:
                self.cache.popitem(last=False)
        return self.cache[name]

    def embed(self, ids):
        out = np.zeros((len(ids), self.D))
        for t, tok in enumerate(ids):
            out[t] = self.g.decode("token_embd.weight", int(tok), 1).astype(np.float64).reshape(-1)
        return out

    def hc(self, x, i, which, final=False):
        g = self.g
        if final:
            pre = "output_hc"
            scale = self.norm_scale("output_hc_norm.weight")
            down, up = self.mat("output_hc_down.weight"), self.mat("output_hc_up.weight")
            return hc_mix(x, scale, down, up, None, self.D, self.HC, self.eps, combine=False)
        pre = "blk.%d.hc_%s" % (i, which)
        scale = self.norm_scale(pre + "_norm.weight")
        return hc_mix(x, scale, self.mat(pre + "_down.weight"), self.mat(pre + "_up.weight"), self.mat(pre + "_inject.weight"),
                      self.D, self.HC, self.eps)

    def gdn_params(self, i):
        p = "blk.%d." % i
        S = self.ssm
        return dict(Hk=S["Hk"], Hv=S["Hv"], dk=S["dk"], dv=S["dv"], K=S["K"], qkv=self.mat(p + "attn_qkv.weight"), z=self.mat(p + "attn_gate.weight"),
                    b=self.mat(p + "ssm_beta.weight"), a=self.mat(p + "ssm_alpha.weight"), out=self.mat(p + "ssm_out.weight"),
                    conv_w=self.g.decode(p + "ssm_conv1d.weight").astype(np.float64).reshape(-1, S["K"]),
                    dt_bias=self.g.vector(p + "ssm_dt.bias"), A=self.g.vector(p + "ssm_a"), norm_w=self.g.vector(p + "ssm_norm.weight"),
                    eps=self.eps, gate_act="sigmoid", emulate=self.emulate,
                    pair=os.environ.get("STARLIGHT_FN_GDN_PAIR", "modulo"))

    def qsa_params(self, i):
        p = "blk.%d." % i
        return dict(H=self.H, KV=self.KV, hd=self.hd, rd=self.rd, theta=self.theta, eps=self.eps, q=self.mat(p + "attn_q.weight"),
                    k=self.mat(p + "attn_k.weight"), v=self.mat(p + "attn_v.weight"), o=self.mat(p + "attn_output.weight"),
                    q_scale=self.norm_scale(p + "attn_q_norm.weight"), k_scale=self.norm_scale(p + "attn_k_norm.weight"), emulate=self.emulate)

    def moe(self, h, i):
        g, p = self.g, "blk.%d." % i
        T = h.shape[0]
        router = self.mat(p + "ffn_gate_inp.weight")
        logits = router(h, self.emulate)
        probs = nm.softmax(logits)
        idx = np.argsort(-probs, axis=-1, kind="stable")[:, :self.K]
        wt = np.take_along_axis(probs, idx, axis=-1)
        wt = wt / np.maximum(wt.sum(-1, keepdims=True), 2.0 ** -14)
        sorted_p = -np.sort(-probs, axis=-1)
        gap = float((sorted_p[:, self.K - 1] - sorted_p[:, self.K]).min())
        out = np.zeros_like(h)
        names = {n: p + "ffn_%s_exps.weight" % n for n in ("gate", "up", "down")}
        tn = {n: g.info(nm_)[0] for n, nm_ in names.items()}
        rows = {"gate": self.FF, "up": self.FF, "down": self.D}
        exp_cache = {}

        def expert(e):
            if e not in exp_cache:
                if len(exp_cache) > 48:
                    exp_cache.pop(next(iter(exp_cache)))
                exp_cache[e] = {n: Weight(g.decode(names[n], e * rows[n], rows[n]).astype(np.float64).reshape(rows[n], -1), True) for n in names}
            return exp_cache[e]
        for t in range(T):
            for k in range(self.K):
                E = expert(int(idx[t, k]))
                hid = silu(E["gate"](h[t:t + 1], self.emulate)) * E["up"](h[t:t + 1], self.emulate)
                out[t] += wt[t, k] * E["down"](hid, self.emulate)[0]
        sg, su, sd = self.mat(p + "ffn_gate_shexp.weight"), self.mat(p + "ffn_up_shexp.weight"), self.mat(p + "ffn_down_shexp.weight")
        sh = sd(silu(sg(h, self.emulate)) * su(h, self.emulate), self.emulate)
        sgate = sigmoid(h @ self.g.vector(p + "ffn_gate_inp_shexp.weight"))[:, None]
        return out + sgate * sh, idx, wt, gap, tn

    def ple_ids(self, tokens):
        m = self.g.meta
        A = "qwen4exp."
        ng, hp = m[A + "ple.ngram_size"], m[A + "ple.heads_per_ngram"]
        mult = [int(v) for v in m[A + "ple.layer_multipliers"]]
        sizes = [int(v) for v in m[A + "ple.head_vocab_sizes"]]
        offs = [int(v) for v in m[A + "ple.head_offsets"]]
        hist = [self.eos] * (ng - 1) + [int(t) for t in tokens]
        n = len(hist)
        prev_eos, last = [], -1
        for p_ in range(n):
            prev_eos.append(last)
            if hist[p_] == self.eos:
                last = p_

        def shifted(s):
            out = []
            for p_ in range(n):
                ok = (p_ - (prev_eos[p_] + 1) >= s) and (p_ - s >= 0)
                out.append(hist[p_ - s] if (s == 0 or ok) else self.eos)
            return out
        sh = [shifted(s) for s in range(ng)]
        ids = np.zeros((len(tokens), (ng - 1) * hp), np.int64)
        for t in range(len(tokens)):
            p_ = t + ng - 1
            for g_ in range(2, ng + 1):
                mixed = sh[0][p_] * mult[0]
                for q in range(1, g_):
                    mixed ^= sh[q][p_] * mult[q]
                for j in range(hp):
                    hh = (g_ - 2) * hp + j
                    ids[t, hh] = mixed % sizes[hh] + offs[hh]
        return ids

    def ple(self, x, ids, layer):
        T, D, HC = x.shape[0], self.D, self.HC
        p = "blk.%d." % layer
        tbl = "per_layer_token_embd.weight"
        emb = np.zeros((T, ids.shape[1] * (self.g.index[tbl][1].dims[0])))
        for t in range(T):
            rows = [self.g.decode(tbl, int(r), 1).astype(np.float64).reshape(-1) for r in ids[t]]
            emb[t] = np.concatenate(rows)
        key = self.mat(p + "ple_key.weight")(emb, self.emulate)
        key = rmsnorm_g(key, self.norm_scale(p + "ple_norm_key.weight"), self.eps, D).reshape(T, HC, D)
        val = self.mat(p + "ple_value.weight")(emb, self.emulate)
        q = rmsnorm_g(x, self.norm_scale(p + "ple_norm_query.weight"), self.eps, D).reshape(T, HC, D)
        gate = (key * q).sum(-1, keepdims=True) / math.sqrt(D)
        gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
        gv = sigmoid(gate) * val[:, None, :]
        gvn = rmsnorm_g(gv.reshape(T, HC * D), self.norm_scale(p + "ple_norm_conv.weight"), self.eps, D)
        cw = self.g.decode(p + "ple_conv1d.weight").astype(np.float64).reshape(-1, 4)
        K, dil = cw.shape[1], self.g.meta["qwen4exp.ple.ngram_size"]
        conv = np.zeros_like(gvn)
        for k in range(K):
            s = (K - 1 - k) * dil
            if s < T:
                conv[s:] += cw[:, k][None, :] * gvn[:T - s]
        return gv.reshape(T, HC * D) + silu(conv)

    def forward(self, ids, n_layers, dump=None):
        T = len(ids)
        D, HC = self.D, self.HC
        t0 = time.time()
        x = np.tile(self.embed(ids), (1, HC))
        positions = np.arange(T)
        if T > 2048:
            raise SystemExit("this spec covers the dense-QSA regime (T <= 2048: the indexer selects every complete group)")
        causal = np.tril(np.ones((T, T), bool))
        states = {}
        manifest = {"ids": [int(v) for v in ids], "layers": []}
        npy_dir = os.path.join(dump, "npy") if dump else None
        if dump:
            os.makedirs(npy_dir, exist_ok=True)
            np.save(os.path.join(npy_dir, "embed.npy"), x[:, :D].astype(F32))
            np.save(os.path.join(npy_dir, "ids.npy"), np.asarray(ids, dtype=np.int32))
        for i in range(n_layers):
            rec = {}
            if i in self.ple_layers:
                pid = self.ple_ids(ids)
                rec["ple_ids"] = pid
                x = x + self.ple(x, pid, i)
                rec["ple_out_streams"] = x.astype(F32)
            mixed, inj = self.hc(x, i, "attn")
            rec["attn_hc_mixed"], rec["attn_hc_inj"] = mixed.astype(F32), inj.astype(F32)
            mix_trace = {}
            if self.is_qsa(i):
                P = self.qsa_params(i)
                P["_trace"] = mix_trace
                y = qsa_block(mixed, P, causal, positions)
                kind = "QSA"
            else:
                P = self.gdn_params(i)
                P["_trace"] = mix_trace
                y, states[i] = gdn_block(mixed, P)
                kind = "GDN"
            rec["mixer_pre"] = mix_trace["mixer_pre"]
            rec["mixer"] = y.astype(F32)
            x = x + y[:, None, :].repeat(HC, 1).reshape(T, HC * D) * np.repeat(inj, D, axis=1)
            rec["after_mixer_streams"] = x.astype(F32)
            mixed2, inj2 = self.hc(x, i, "ffn")
            rec["ffn_hc_mixed"], rec["ffn_hc_inj"] = mixed2.astype(F32), inj2.astype(F32)
            m, idx, wt, gap, tn = self.moe(mixed2, i)
            rec["router_ids"], rec["router_w"], rec["moe"] = idx.astype(np.int32), wt.astype(F32), m.astype(F32)
            x = x + m[:, None, :].repeat(HC, 1).reshape(T, HC * D) * np.repeat(inj2, D, axis=1)
            rec["out"] = x.astype(F32)
            self.log("  layer %2d %s  experts %s  router gap %.3g  |x|max %.4g  [%.0fs]" % (i, kind, "/".join(sorted(set(tn.values()))), gap, np.abs(x).max(), time.time() - t0))
            manifest["layers"].append({"layer": i, "kind": kind, "router_gap": gap, "expert_types": tn})
            if dump:
                for key, val in rec.items():
                    np.save(os.path.join(npy_dir, "L%02d.%s.npy" % (i, key)), val)
        if dump:
            json.dump(manifest, open(os.path.join(dump, "manifest.json"), "w"), indent=1)
        return x

    def final_logits(self, x_final, rows_last=1, chunk=8192):
        fm, _ = self.hc(x_final, 0, None, final=True)
        name = "output.weight"
        n_vocab = self.g.index[name][1].n_elements // self.g.index[name][1].dims[0]
        act = q81(fm[-rows_last:]) if self.emulate else fm[-rows_last:]
        out = np.zeros((rows_last, n_vocab))
        for r0 in range(0, n_vocab, chunk):
            n = min(chunk, n_vocab - r0)
            out[:, r0:r0 + n] = act @ self.g.decode(name, r0, n).astype(np.float64).T
        return fm, out


def tokens_from_vocab(g, text):
    toks = g.meta["tokenizer.ggml.tokens"]
    vocab = {t: i for i, t in enumerate(toks)}
    ids = []
    for wi, w in enumerate(text.split(" ")):
        s = w if wi == 0 else "\u0120" + w
        if s in vocab:
            ids.append(vocab[s])
        else:
            for ch in s.encode("utf-8"):
                ids.append(vocab[chr(ch) if 33 <= ch < 127 else chr(0x100 + ch) if ch < 33 else chr(ch + 0x42)])
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data", default=os.path.normpath(os.path.join(HERE, "..", "..", "..", "tests", "data", "flash_next_tiny")))
    ap.add_argument("--gguf", action="append", default=[])
    ap.add_argument("--text", default="The capital of France is")
    ap.add_argument("--ids", default="")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dump", default="")
    ap.add_argument("--no-q81", action="store_true")
    ap.add_argument("--logits", action="store_true", help="(needs all layers) final HC mix + full-vocabulary logits of the last token")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.data)
    r = Real(a.gguf, emulate=not a.no_q81)
    ids = [int(v) for v in a.ids.split(",")] if a.ids else tokens_from_vocab(r.g, a.text)
    r.log("tokens:", ids, "layers:", a.layers, "q8_1 emulation:", r.emulate)
    x = r.forward(ids, a.layers, a.dump or None)
    if a.logits:
        if a.layers != r.L:
            raise SystemExit("--logits needs --layers %d (the whole model)" % r.L)
        t0 = time.time()
        fm, lg = r.final_logits(x)
        top = np.argsort(-lg[-1])[:20]
        toks = r.g.meta["tokenizer.ggml.tokens"]
        r.log("final-mix |max| %.4g ; top-20 next tokens after %s  [%.0fs]" % (np.abs(fm).max(), ids, time.time() - t0))
        for k in top:
            r.log("   %7d %10.4f  %r" % (k, lg[-1][k], toks[k].replace("\u0120", " ")))
        if a.dump:
            np.save(os.path.join(a.dump, "npy", "final_mix.npy"), fm.astype(F32))
            np.save(os.path.join(a.dump, "npy", "logits_last.npy"), lg[-1].astype(F32))
            json.dump({"top20": [[int(k), float(lg[-1][k])] for k in top]}, open(os.path.join(a.dump, "logits_top20.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
