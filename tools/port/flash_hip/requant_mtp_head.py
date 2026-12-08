#!/usr/bin/env python3
import argparse, ctypes, datetime, hashlib, json, os, re, sys
import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", "/home/alice/wt-llama-dflash2/gguf-py"))
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT
from gguf.quants import dequantize

TYPES = {"iq4_xs": QT.IQ4_XS, "q4_k": QT.Q4_K, "iq4_nl": QT.IQ4_NL}
ROLES = {"ffn_gate_exps": "gu", "ffn_up_exps": "gu", "ffn_down_exps": "down"}
DENSE_ATTN = re.compile(r"^blk\.\d+\.(attn_q|attn_k|attn_v|attn_output|nextn\.eh_proj|ffn_(gate|up|down)_shexp)\.weight$")
DENSE_HC = re.compile(r"^(output_hc|blk\.\d+\.hc_(attn|ffn))_(down|up)\.weight$")
PAGE = 4096
RELRMS_BOUND = {QT.Q4_K: 0.12, QT.IQ4_NL: 0.12, QT.IQ4_XS: 0.12}


def sha256_of(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def logical_shape(t):
    return tuple(int(x) for x in t.shape)


def sample_experts(nexp):
    return sorted({0, nexp // 2, nexp - 1}) if nexp > 1 else [0]


def rel_rms(a, b):
    return float(np.sqrt(np.sum((a - b) ** 2) / max(np.sum(a * a), 1e-30)))


def decode(t, e, nrows, n_per_row, nexp):
    raw = t.data.reshape(nexp, -1)[e] if nexp > 1 else t.data.reshape(-1)
    return dequantize(raw, t.tensor_type).astype(np.float32).reshape(nrows, n_per_row)


def verify(src_path, dst_path):
    rs, rd = GGUFReader(src_path), GGUFReader(dst_path)
    rep = {"problems": [], "touched": [], "by_type_bytes": {}, "zero_pages": 0, "tensors": len(rd.tensors)}
    bad = rep["problems"].append
    ks, kd = set(rs.fields), set(rd.fields)
    skip = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
    if (ks ^ kd) - skip:
        bad(f"V1 metadata keys differ: {sorted((ks ^ kd) - skip)[:6]}")
    ts = {t.name: t for t in rs.tensors}
    td = {t.name: t for t in rd.tensors}
    if set(ts) != set(td):
        bad(f"V1 tensor sets differ: missing {sorted(set(ts) - set(td))[:4]} extra {sorted(set(td) - set(ts))[:4]}")
    for name, a in ts.items():
        b = td.get(name)
        if b is None:
            continue
        if logical_shape(a) != logical_shape(b):
            bad(f"V1 {name}: shape {logical_shape(a)} -> {logical_shape(b)}")
            continue
        if a.tensor_type == b.tensor_type:
            if not np.array_equal(np.asarray(a.data).reshape(-1), np.asarray(b.data).reshape(-1)):
                bad(f"V2 {name}: same type {a.tensor_type.name} but bytes differ")
            continue
        ne = logical_shape(a)
        n_per_row, nrows, nexp = ne[0], ne[1], (ne[2] if len(ne) > 2 else 1)
        errs = []
        for e in sample_experts(nexp):
            errs.append(rel_rms(decode(a, e, nrows, n_per_row, nexp), decode(b, e, nrows, n_per_row, nexp)))
        worst = max(errs)
        rep["touched"].append({"name": name, "from": a.tensor_type.name, "to": b.tensor_type.name, "bytes_from": int(a.n_bytes), "bytes_to": int(b.n_bytes), "rel_rms_sampled_max": round(worst, 5), "rel_rms_sampled": [round(x, 5) for x in errs]})
        if not (worst < RELRMS_BOUND.get(b.tensor_type, 0.12)):
            bad(f"V3 {name}: {a.tensor_type.name} -> {b.tensor_type.name} relRMS {worst:.4f} over the bound")
    for name, b in td.items():
        raw = np.asarray(b.data).reshape(-1).view(np.uint8)
        rep["by_type_bytes"][b.tensor_type.name] = rep["by_type_bytes"].get(b.tensor_type.name, 0) + int(raw.size)
        if raw.size >= PAGE:
            pages = raw[: (raw.size // PAGE) * PAGE].reshape(-1, PAGE)
            z = int((~pages.any(axis=1)).sum())
            if z:
                rep["zero_pages"] += z
                bad(f"V4 {name}: {z} all-zero 4 KiB page(s) of {pages.shape[0]}")
    return not rep["problems"], rep


def bake(a):
    lib = ctypes.CDLL(a.ggml)
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    out_type = {"gu": TYPES[a.gu], "down": TYPES[a.down]}
    for t in list(out_type.values()) + [QT.Q4_K, QT.IQ4_NL]:
        lib.ggml_quantize_init(int(t))

    r = GGUFReader(a.src)
    arch = bytes(r.fields["general.architecture"].parts[r.fields["general.architecture"].data[0]]).decode()
    part = a.dst + ".partial"
    if os.path.exists(a.dst):
        sys.exit(f"{a.dst} exists: refusing to overwrite (an artifact keeps its hash; pick a new name)")
    w = GGUFWriter(part, arch)
    skip = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"}
    for name, f in r.fields.items():
        if name in skip:
            continue
        w.add_key_value(name, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)
    plan = []
    for t in r.tensors:
        role = next((v for k, v in ROLES.items() if k in t.name), None) if a.experts == "q4" else None
        if role is None and a.dense != "none" and t.tensor_type == QT.Q8_0 and (DENSE_ATTN.match(t.name) or (a.dense == "all" and DENSE_HC.match(t.name))):
            role = "dense"
        plan.append((t, role))
    total_in = total_out = 0
    for t, role in plan:
        if role is None:
            total_in += int(t.n_bytes)
            total_out += int(t.n_bytes)
            w.add_tensor(t.name, t.data, raw_shape=t.data.shape, raw_dtype=t.tensor_type)
            continue
        assert t.tensor_type == QT.Q8_0, f"{t.name}: expected Q8_0, got {t.tensor_type.name}"
        ne = [int(x) for x in t.shape]
        n_per_row, nrows, nexp = ne[0], ne[1], (ne[2] if len(ne) > 2 else 1)
        ot = (QT.Q4_K if n_per_row % 256 == 0 else QT.IQ4_NL) if role == "dense" else out_type[role]
        row_bytes = int(lib.ggml_row_size(int(ot), n_per_row))
        out = np.empty((nexp, nrows, row_bytes), dtype=np.uint8)
        src = t.data.reshape(nexp, -1)
        for e in range(nexp):
            x = dequantize(src[e], QT.Q8_0).astype(np.float32).reshape(nrows, n_per_row)
            x = np.ascontiguousarray(x)
            got = lib.ggml_quantize_chunk(int(ot), x.ctypes.data, out[e].ctypes.data, 0, nrows, n_per_row, None)
            assert got == nrows * row_bytes, (got, nrows * row_bytes)
        if len(ne) == 2:
            out = out.reshape(nrows, row_bytes)
        total_in += int(t.n_bytes)
        total_out += out.nbytes
        print(f"{t.name}: Q8_0 {int(t.n_bytes) / 2**20:.0f} MiB -> {ot.name} {out.nbytes / 2**20:.0f} MiB  (rows {nrows} x {n_per_row}, experts {nexp})", flush=True)
        w.add_tensor(t.name, out, raw_dtype=ot)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"wrote {part}: {total_out / 2**30:.2f} GiB (from {total_in / 2**30:.2f} GiB); verifying", flush=True)
    ok, rep = verify(a.src, part)
    if not ok:
        for p in rep["problems"]:
            print("VERIFY FAIL:", p, flush=True)
        os.remove(part)
        sys.exit("bake failed verification; the partial file was removed")
    os.replace(part, a.dst)
    write_provenance(a, rep, total_in, total_out)
    print(f"verified and renamed -> {a.dst}", flush=True)


def write_provenance(a, rep, total_in, total_out):
    src_sha = sha256_of(a.src)
    dst_sha = sha256_of(a.dst)
    prov = {
        "artifact": os.path.basename(a.dst),
        "kind": "MTP head requant (artifact -> artifact A/B arm; the BF16 head is not on this box, the Q8_0 head is within 0.5 % RMS of it, the 4-bit step dominates the error)",
        "tool": os.path.relpath(os.path.abspath(__file__)),
        "tool_sha256": sha256_of(os.path.abspath(__file__)),
        "args": {"experts": a.experts, "gu": a.gu, "down": a.down, "dense": a.dense},
        "source": {"path": a.src, "sha256": src_sha},
        "sha256": dst_sha,
        "bytes": os.path.getsize(a.dst),
        "tensor_bytes_in": total_in,
        "tensor_bytes_out": total_out,
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "census": {"zero_4k_pages": rep["zero_pages"], "by_type_bytes": rep["by_type_bytes"], "tensors": rep["tensors"]},
        "touched": rep["touched"],
    }
    with open(a.dst + ".provenance.json", "w") as f:
        json.dump(prov, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--experts", default="q4", choices=["q4", "none"])
    ap.add_argument("--gu", default="q4_k", choices=["iq4_xs", "q4_k"])
    ap.add_argument("--down", default="iq4_nl", choices=["iq4_nl"])
    ap.add_argument("--dense", default="none", choices=["none", "attn", "all"])
    ap.add_argument("--ggml", default="/home/alice/beellama.cpp/build/bin/libggml-base.so")
    ap.add_argument("--verify", action="store_true", help="only verify DST against SRC (V1-V4) and write DST.provenance.json")
    a = ap.parse_args()
    if a.verify:
        ok, rep = verify(a.src, a.dst)
        for t in rep["touched"]:
            print(f"{t['name']}: {t['from']} -> {t['to']}  relRMS(sampled max) {t['rel_rms_sampled_max']:.4f}")
        print(f"{a.dst}: {rep['tensors']} tensors, zero pages {rep['zero_pages']}, bytes by type {rep['by_type_bytes']}")
        for p in rep["problems"]:
            print("VERIFY FAIL:", p)
        print("VERIFY", "OK" if ok else "FAILED")
        if ok and not os.path.exists(a.dst + ".provenance.json"):
            tb_in = sum(t["bytes_from"] for t in rep["touched"])
            tb_out = sum(t["bytes_to"] for t in rep["touched"])
            kinds = sorted({t["to"] for t in rep["touched"]})
            a.experts = "q4" if any("exps" in t["name"] for t in rep["touched"]) else "none"
            a.dense = "all" if any("hc_" in t["name"] for t in rep["touched"]) else ("attn" if any(("attn_" in t["name"] or "shexp" in t["name"]) for t in rep["touched"]) else "none")
            write_provenance(a, rep, tb_in, tb_out)
            print("provenance written (arguments inferred from the file):", {"experts": a.experts, "dense": a.dense, "types": kinds})
        sys.exit(0 if ok else 1)
    bake(a)


if __name__ == "__main__":
    main()
