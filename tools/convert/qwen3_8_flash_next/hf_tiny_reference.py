#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

torch.set_num_threads(2)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy_mini_ref as NR
import transformers
from transformers.models.qwen4_exp import modeling_qwen4_exp as M
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

EOS = 1


def tiny_config():
    return Qwen4ExpTextConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        num_experts_per_tok=4, num_experts=16, hc_count=4, hc_lowrank=8,
        ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=16, seed=1234, split_ngram_parts=4,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.5,
                         "mrope_section": [3, 3, 2], "mrope_interleaved": True},
        eos_token_id=EOS, pad_token_id=0, bos_token_id=EOS,
    )


def sharpen(model, gen):
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.gate.weight.copy_(torch.randn(layer.mlp.gate.weight.shape, generator=gen) * 2.5)
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "indexer"):
                w = layer.self_attn.indexer.index_qk_proj.weight
                w.copy_(torch.randn(w.shape, generator=gen) * 0.5)
        for layer in model.model.layers:
            if getattr(layer, "ple", None) is not None:
                w = layer.ple.conv1d.weight
                w.copy_(torch.randn(w.shape, generator=gen) * 0.1)
        for mod in model.modules():
            if isinstance(mod, M.Qwen4ExpTextRMSNorm):
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=gen) * 0.2)
            elif isinstance(mod, M.Qwen4ExpTextRMSNormGated):
                mod.weight.copy_(1.0 + torch.randn(mod.weight.shape, generator=gen) * 0.1)


class LiveData:

    def __init__(self, model, cfg):
        self.c = cfg.to_dict()
        self.D, self.HC, self.eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
        self.sd = {k: v.detach().double().numpy() for k, v in model.state_dict().items()}

    def w(self, name):
        return self.sd[name]


def last_token_margins(model, cfg, live, ids):
    rows, hs, qsa_in = [], [], {}
    for i, layer in enumerate(model.model.layers):
        hs.append(layer.mlp.gate.register_forward_hook(lambda _m, _i, o: rows.append(o[0][-1].detach())))
        if layer.layer_type != "linear_attention":
            def pre(_m, args, kwargs, i=i):
                qsa_in[i] = (kwargs["hidden_states"] if "hidden_states" in kwargs else args[0])[0].detach().double().numpy()
            hs.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    try:
        with torch.no_grad():
            model(input_ids=torch.tensor([ids]), use_cache=False)
    finally:
        for h in hs:
            h.remove()
    k = cfg.num_experts_per_tok
    router = min((lambda v: (v[k - 1] - v[k]).item())(torch.topk(r.float(), k + 1)[0]) for r in rows)
    index = min([NR.indexer_mask(live, h, i)[1] for i, h in qsa_in.items()] + [float("inf")])
    return router, index


def choose_tokens(model, cfg, live, n, gen, thr_router, thr_index, tries=160):
    ids, eos_done, worst_r, worst_i = [], False, float("inf"), float("inf")
    for t in range(n):
        want_eos = (not eos_done) and t >= n // 2
        cands = ([EOS] if want_eos else []) + torch.randint(2, cfg.vocab_size, (tries,), generator=gen).tolist()
        best, best_score, best_ri = None, -1.0, (0.0, 0.0)
        for c in cands:
            r, ix = last_token_margins(model, cfg, live, ids + [c])
            score = min(r / thr_router, ix / thr_index)
            if score > best_score:
                best, best_score, best_ri = c, score, (r, ix)
            if score >= 1.0:
                break
        ids.append(best)
        worst_r, worst_i = min(worst_r, best_ri[0]), min(worst_i, best_ri[1])
        eos_done = eos_done or best == EOS
    return ids, worst_r, worst_i


def to_np(t):
    return t.detach().cpu().numpy()


class Capture:
    def __init__(self):
        self.t = {}
        self.handles = []

    def put(self, name, value):
        if isinstance(value, (tuple, list)):
            for i, v in enumerate(value):
                self.put("%s.%d" % (name, i), v)
        elif isinstance(value, torch.Tensor):
            self.t[name] = to_np(value)

    def out(self, name, module, pick=None):
        def h(_m, _i, o):
            self.put(name, pick(o) if pick else o)
        self.handles.append(module.register_forward_hook(h))

    def inp(self, name, module, index=0):
        def h(_m, args):
            self.put(name, args[index])
        self.handles.append(module.register_forward_pre_hook(h))

    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def attach(cap, model):
    m = model.model
    cap.out("embed", m.embed_tokens)
    for i, layer in enumerate(m.layers):
        p = "L%d" % i
        cap.inp(p + ".in", layer)
        cap.out(p + ".out", layer)
        if layer.ple is not None:
            cap.out(p + ".ple", layer.ple)
            cap.inp(p + ".ple_ngram_ids", layer.ple.ple_embedding.ngram_embedding)
            cap.out(p + ".ple_ngram_rows", layer.ple.ple_embedding)
        cap.out(p + ".attn_hc", layer.attn_hyper_connection)
        if layer.layer_type == "linear_attention":
            cap.out(p + ".mixer", layer.linear_attn)
        else:
            cap.out(p + ".mixer", layer.self_attn, pick=lambda o: o[0])
            cap.out(p + ".index_mask", layer.self_attn.indexer)
        cap.out(p + ".mlp_hc", layer.mlp_hyper_connection)
        cap.out(p + ".router", layer.mlp.gate)
        cap.out(p + ".shared_expert", layer.mlp.shared_expert)
        cap.out(p + ".moe", layer.mlp)
    cap.out("final_mix", m.hyper_connection_mixer)
    cap.out("logits", model.lm_head)


def margins(cap, cfg):
    out = {}
    for name, a in cap.t.items():
        if name.endswith(".router.0"):
            v, _ = torch.topk(torch.from_numpy(a).float(), cfg.num_experts_per_tok + 1, dim=-1)
            out[name[:-2]] = (v[:, cfg.num_experts_per_tok - 1] - v[:, cfg.num_experts_per_tok]).min().item()
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, arr):
    arr = np.ascontiguousarray(arr)
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8)
    elif arr.dtype == np.int64 or arr.dtype == np.int32 or arr.dtype == np.uint8:
        pass
    else:
        arr = arr.astype(np.float32)
    with open(path, "wb") as f:
        f.write(arr.tobytes())
    return arr.dtype.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0, help="weight seed; the token stream is then searched for decisive routing")
    ap.add_argument("--attempt", type=int, default=2, help="token-search restart index: some streams leave a plausible misreading undetected (see numpy_mini_ref.RED_LEGS)")
    ap.add_argument("--min-index-gap", type=float, default=0.03, help="token search target / refuse goldens with a smaller selected/unselected index-block score gap")
    ap.add_argument("--min-margin", type=float, default=0.05, help="token search target / refuse goldens whose router top-k LOGIT margin is smaller")
    a = ap.parse_args()

    cfg = tiny_config()
    torch.manual_seed(a.seed)
    model = M.Qwen4ExpForCausalLM(cfg).eval().float()
    sharpen(model, torch.Generator().manual_seed(a.seed + 1))

    g = torch.Generator().manual_seed(a.seed + 2 + 1000 * a.attempt)
    live = LiveData(model, cfg)
    chosen, sr, si = choose_tokens(model, cfg, live, a.tokens, g, a.min_margin, a.min_index_gap)
    ids = torch.tensor([chosen])
    print("token search: worst router gap %.4f, worst index-block gap %.4f, EOS at position %s"
          % (sr, si, chosen.index(EOS) if EOS in chosen else None))
    if si < a.min_index_gap:
        print("REFUSED: index-block gap %.4g < %g" % (si, a.min_index_gap), file=sys.stderr)
        return 2

    cap = Capture()
    attach(cap, model)
    with torch.no_grad():
        full = model(input_ids=ids, use_cache=False).logits
    cap.clear()
    mg = margins(cap, cfg)
    worst = min(mg.values())
    print("router top-k logit margins:", {k: round(v, 5) for k, v in mg.items()}, "worst", round(worst, 6))
    if worst < a.min_margin:
        print("REFUSED: a router margin below %g would make the goldens fragile; try another --seed or a lower --min-margin" % a.min_margin, file=sys.stderr)
        return 2

    steps = [(0, a.tokens - 6)]
    pos = a.tokens - 6
    for _ in range(3):
        steps.append((pos, pos + 1)); pos += 1
    steps.append((pos, pos + 3))
    cache = transformers.DynamicCache(config=cfg)
    step_logits = []
    inc_err = 0.0
    with torch.no_grad():
        for lo, hi in steps:
            o = model(input_ids=ids[:, lo:hi], past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            step_logits.append(to_np(o.logits))
            inc_err = max(inc_err, float(np.abs(to_np(o.logits) - to_np(full[:, lo:hi])).max()))
    print("incremental-vs-full max |dlogit| (HF's own cache consistency):", inc_err)

    os.makedirs(os.path.join(a.out, "weights"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "golden"), exist_ok=True)
    files = {}
    for name, p in list(model.named_parameters()) + [(n, b) for n, b in model.named_buffers() if b.dtype == torch.long]:
        kind = ".i64" if p.dtype == torch.long else ".f32"
        path = os.path.join(a.out, "weights", name + kind)
        dt = dump(path, to_np(p))
        files["weights/" + name + kind] = {"shape": list(p.shape), "dtype": dt, "sha256": sha256_file(path)}
    for name, arr in cap.t.items():
        if name.endswith(".index_mask"):
            arr = (arr.astype(np.uint8) if arr.dtype == np.bool_ else (arr == 0).astype(np.uint8))
        kind = {"int64": ".i64", "int32": ".i32", "uint8": ".u8", "bool": ".u8"}.get(arr.dtype.name, ".f32")
        path = os.path.join(a.out, "golden", name + kind)
        dt = dump(path, arr)
        files["golden/" + name + kind] = {"shape": list(arr.shape), "dtype": dt, "sha256": sha256_file(path)}
    for k, lg in enumerate(step_logits):
        path = os.path.join(a.out, "golden", "step_%d_logits.f32" % k)
        dump(path, lg)
        files["golden/step_%d_logits.f32" % k] = {"shape": list(lg.shape), "dtype": "float32", "sha256": sha256_file(path)}
    path = os.path.join(a.out, "golden", "input_ids.i64")
    dump(path, to_np(ids))
    files["golden/input_ids.i64"] = {"shape": list(ids.shape), "dtype": "int64", "sha256": sha256_file(path)}

    manifest = {
        "what": "HF qwen4_exp tiny-model goldens (CPU, float32); see hf_tiny_reference.py",
        "torch": torch.__version__, "transformers": transformers.__version__, "seed": a.seed,
        "config": {k: v for k, v in cfg.to_dict().items() if k not in ("architectures", "transformers_version", "dtype")},
        "layer_types": cfg.layer_types,
        "tokens": ids[0].tolist(), "eos_token_id": EOS, "token_attempt": a.attempt,
        "incremental_steps": [list(s) for s in steps],
        "incremental_vs_full_max_abs_logit_diff": inc_err,
        "router_topk_logit_margins": mg,
        "indexer_min_block_score_gap": si,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "files": files,
    }
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    total = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(a.out) for fn in fns)
    print("wrote %d files, %.2f MB, to %s" % (len(files) + 1, total / 1e6, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
