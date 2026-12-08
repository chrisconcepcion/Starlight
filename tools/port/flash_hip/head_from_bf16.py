#!/usr/bin/env python3
import argparse, ctypes, datetime, hashlib, json, os, struct, sys
import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", "/home/alice/wt-llama-dflash2/gguf-py"))
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT
from gguf.quants import dequantize

SRC = "/home/alice/models/flash_next_bf16/mtp_head_bf16.safetensors"
TEMPLATE = "/home/alice/models/flash_next_iq3s/mtp-Qwen3.8-Flash-Next-Q8_0.gguf"
GGML = "/home/alice/beellama.cpp/build/bin/libggml-base.so"
TYPES = {"f32": QT.F32, "bf16": QT.BF16, "q8_0": QT.Q8_0, "q6_k": QT.Q6_K, "q5_k": QT.Q5_K, "q4_k": QT.Q4_K, "q5_0": QT.Q5_0, "q5_1": QT.Q5_1, "q4_0": QT.Q4_0, "iq4_nl": QT.IQ4_NL,
         "iq4_xs": QT.IQ4_XS, "iq3_s": QT.IQ3_S, "iq3_xxs": QT.IQ3_XXS, "iq2_s": QT.IQ2_S, "iq2_xs": QT.IQ2_XS, "iq2_xxs": QT.IQ2_XXS, "q3_k": QT.Q3_K}
K256 = {QT.Q6_K, QT.Q5_K, QT.Q4_K, QT.IQ4_XS, QT.IQ3_S, QT.IQ3_XXS, QT.IQ2_S, QT.IQ2_XS, QT.IQ2_XXS, QT.Q3_K}
CLASS_OF = [
    ("ffn_gate_exps", "gu"), ("ffn_up_exps", "gu"), ("ffn_down_exps", "down"),
    ("ffn_gate_shexp", "shexp"), ("ffn_up_shexp", "shexp"), ("ffn_down_shexp", "shexp"),
    ("nextn.eh_proj", "eh"), ("attn_q.weight", "attn"), ("attn_k.weight", "attn"), ("attn_v.weight", "attn"), ("attn_output.weight", "attn"),
    ("hc_", "hc"),
]


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


class Safetensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.hdr = json.loads(f.read(n))
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def get(self, name):
        t = self.hdr[name]
        a, b = t["data_offsets"]
        assert t["dtype"] == "BF16", (name, t["dtype"])
        raw = self.mm[self.base + a:self.base + b].view(np.uint16).reshape(t["shape"])
        return raw


def source_of(st, gname, expert=None):
    L = "mtp.layers.0."

    def f(n):
        return bf16_to_f32(st.get(n))
    simple = {
        "blk.48.attn_k.weight": L + "self_attn.k_proj.weight", "blk.48.attn_v.weight": L + "self_attn.v_proj.weight", "blk.48.attn_q.weight": L + "self_attn.q_proj.weight",
        "blk.48.attn_output.weight": L + "self_attn.o_proj.weight",
        "blk.48.ffn_down_shexp.weight": L + "mlp.shared_expert.down_proj.weight", "blk.48.ffn_gate_shexp.weight": L + "mlp.shared_expert.gate_proj.weight",
        "blk.48.ffn_up_shexp.weight": L + "mlp.shared_expert.up_proj.weight",
        "blk.48.hc_attn_down.weight": L + "attn_hyper_connection.input_mix_weight_down.weight", "blk.48.hc_attn_up.weight": L + "attn_hyper_connection.input_mix_weight_up.weight",
        "blk.48.hc_attn_inject.weight": L + "attn_hyper_connection.block_inject_weight.weight",
        "blk.48.hc_ffn_down.weight": L + "mlp_hyper_connection.input_mix_weight_down.weight", "blk.48.hc_ffn_up.weight": L + "mlp_hyper_connection.input_mix_weight_up.weight",
        "blk.48.hc_ffn_inject.weight": L + "mlp_hyper_connection.block_inject_weight.weight",
        "output_hc_down.weight": "mtp.hyper_connection_mixer.input_mix_weight_down.weight", "output_hc_up.weight": "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    }
    if gname in simple:
        return f(simple[gname])
    if gname == "blk.48.nextn.eh_proj.weight":
        e, h = f("mtp.fc_embedding.weight"), f("mtp.fc_hidden.weight")
        return np.concatenate([e, h], axis=1)
    if gname in ("blk.48.ffn_gate_exps.weight", "blk.48.ffn_up_exps.weight"):
        gu = st.get(L + "mlp.experts.gate_up_proj")
        half = 640
        sl = slice(0, half) if "gate" in gname else slice(half, 2 * half)
        return bf16_to_f32(gu[expert][sl]) if expert is not None else bf16_to_f32(gu[:, sl, :])
    if gname == "blk.48.ffn_down_exps.weight":
        d = st.get(L + "mlp.experts.down_proj")
        return bf16_to_f32(d[expert]) if expert is not None else bf16_to_f32(d)
    raise KeyError(gname)


def ggml_lib():
    lib = ctypes.CDLL(GGML)
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_quantize_requires_imatrix.restype = ctypes.c_bool
    lib.ggml_quantize_requires_imatrix.argtypes = [ctypes.c_int]
    return lib


def quant(lib, x, t, imatrix=None):
    rows, n = x.shape
    rb = int(lib.ggml_row_size(int(t), n))
    out = np.empty((rows, rb), dtype=np.uint8)
    x = np.ascontiguousarray(x, dtype=np.float32)
    got = lib.ggml_quantize_chunk(int(t), x.ctypes.data, out.ctypes.data, 0, rows, n, imatrix.ctypes.data if imatrix is not None else None)
    assert got == rows * rb, (got, rows * rb, t)
    return out


def rel(a, b):
    return float(np.sqrt(np.sum((a - b) ** 2) / max(np.sum(b * b), 1e-30)))


def deq(raw, t, shape):
    return dequantize(np.ascontiguousarray(raw).reshape(-1), t).astype(np.float32).reshape(shape)


def validate(a):
    lib = ggml_lib()
    lib.ggml_quantize_init(int(QT.Q8_0))
    st = Safetensors(a.src)
    r = GGUFReader(a.template)
    bad = 0
    print(f"{'tensor':36s} {'bytes equal':>11s} {'relRMS(deq Q8(BF16) vs template)':>34s}  verdict")
    for t in r.tensors:
        if t.tensor_type != QT.Q8_0 or t.name in ("output.weight", "token_embd.weight"):
            continue
        ne = [int(x) for x in t.shape]
        n_per_row, nrows, nexp = ne[0], ne[1], (ne[2] if len(ne) > 2 else 1)
        raw = np.asarray(t.data).reshape(nexp, -1) if nexp > 1 else np.asarray(t.data).reshape(1, -1)
        es = [0, nexp // 2, nexp - 1] if nexp > 1 else [None]
        eq_all, errs = True, []
        for k, e in enumerate(es):
            x = source_of(st, t.name, expert=e)
            x = x.reshape(nrows, n_per_row)
            q = quant(lib, x, QT.Q8_0)
            ref = raw[e if e is not None else 0].reshape(nrows, -1)
            eq_all &= bool(np.array_equal(q, ref))
            errs.append(rel(deq(q, QT.Q8_0, (nrows, n_per_row)), deq(ref, QT.Q8_0, (nrows, n_per_row))))
        worst = max(errs)
        ok = worst < 5e-3
        bad += not ok
        print(f"{t.name:36s} {str(eq_all):>11s} {worst:34.2e}  {'OK' if ok else 'MAPPING WRONG'}")
    print("VALIDATE", "OK: every matrix of the head maps onto the template" if not bad else f"FAILED ({bad} tensors)")
    return 0 if not bad else 1


def class_of(name):
    for s, c in CLASS_OF:
        if s in name:
            return c
    return None


def bake(a):
    lib = ggml_lib()
    st = Safetensors(a.src)
    r = GGUFReader(a.template)
    want = {c: TYPES[getattr(a, c)] for c in ("gu", "down", "attn", "shexp", "eh", "hc")}
    fb32 = TYPES[a.fallback32]
    for t in set(want.values()) | {fb32}:
        lib.ggml_quantize_init(int(t))
        if lib.ggml_quantize_requires_imatrix(int(t)):
            sys.exit(f"{t.name} needs an importance matrix; --imatrix is not wired yet")
    if os.path.exists(a.bake):
        sys.exit(f"{a.bake} exists: refusing to overwrite")
    arch = bytes(r.fields["general.architecture"].parts[r.fields["general.architecture"].data[0]]).decode()
    part = a.bake + ".partial"
    w = GGUFWriter(part, arch)
    skip = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    for name, f in r.fields.items():
        if name in skip:
            continue
        w.add_key_value(name, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
    rep, tin, tout = [], 0, 0
    for t in r.tensors:
        c = class_of(t.name) if t.tensor_type == QT.Q8_0 and t.name not in ("output.weight", "token_embd.weight") else None
        if c is None:
            tin += int(t.n_bytes); tout += int(t.n_bytes)
            w.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
            continue
        ne = [int(x) for x in t.shape]
        n_per_row, nrows, nexp = ne[0], ne[1], (ne[2] if len(ne) > 2 else 1)
        ot = want[c]
        if ot in K256 and n_per_row % 256:
            ot = fb32
        if ot not in K256 and ot in (QT.Q8_0, QT.Q5_0, QT.Q5_1, QT.Q4_0, QT.IQ4_NL) and n_per_row % 32:
            sys.exit(f"{t.name}: row {n_per_row} is not a multiple of 32")
        rb = int(lib.ggml_row_size(int(ot), n_per_row))
        out = np.empty((nexp, nrows, rb), dtype=np.uint8)
        errs = []
        for e in range(nexp):
            x = source_of(st, t.name, expert=e if nexp > 1 else None).reshape(nrows, n_per_row)
            out[e] = quant(lib, x, ot)
            if e in (0, nexp // 2, nexp - 1):
                errs.append(rel(deq(out[e], ot, (nrows, n_per_row)), x))
        if nexp == 1:
            out = out.reshape(nrows, rb)
        tin += int(t.n_bytes); tout += out.nbytes
        rep.append({"name": t.name, "class": c, "to": ot.name, "bytes": out.nbytes, "relRMS_vs_BF16": round(max(errs), 5)})
        print(f"{t.name}: {c} -> {ot.name} {out.nbytes / 2**20:.0f} MiB  relRMS vs BF16 {max(errs):.4f}", flush=True)
        w.add_tensor(t.name, out, raw_dtype=ot)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=False); w.close()
    os.replace(part, a.bake)
    prov = {"artifact": os.path.basename(a.bake), "label": a.name, "kind": "MTP head baked from BF16 (head_from_bf16.py)", "tool_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
            "source": {"bf16": a.src, "template": a.template}, "classes": {c: want[c].name for c in want}, "fallback32": fb32.name, "tensors": rep, "bytes": os.path.getsize(a.bake),
            "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    with open(a.bake, "rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    prov["sha256"] = h.hexdigest()
    json.dump(prov, open(a.bake + ".provenance.json", "w"), indent=1)
    print(f"wrote {a.bake}: {prov['bytes'] / 2**30:.3f} GiB, sha256 {prov['sha256'][:16]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--template", default=TEMPLATE)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--bake")
    ap.add_argument("--name", default="")
    for c in ("gu", "down", "attn", "shexp", "eh", "hc"):
        ap.add_argument("--" + c, default="q8_0", choices=sorted(TYPES))
    ap.add_argument("--fallback32", default="iq4_nl", choices=["q8_0", "q5_0", "q5_1", "q4_0", "iq4_nl"])
    a = ap.parse_args()
    if a.validate:
        sys.exit(validate(a))
    if a.bake:
        bake(a)
        return
    ap.error("--validate or --bake DST")


if __name__ == "__main__":
    main()
