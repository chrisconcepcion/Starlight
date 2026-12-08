#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import sys

import numpy as np

from ggml_quants_ref import DECODERS, dequantize
from gguf_reader import parse_header, read_range

SAMPLES = [
    ("IQ4_NL", "blk.0.ffn_down_exps.weight", 3, 0, 8),
    ("IQ3_XXS", "blk.0.ffn_gate_exps.weight", 3, 0, 2),
    ("IQ2_S", "blk.1.ffn_gate_exps.weight", 3, 0, 2),
    ("IQ3_S", "blk.17.ffn_gate_exps.weight", 3, 0, 2),
    ("Q2_0", "blk.1.ffn_down_exps.weight", 3, 0, 8),
    ("IQ4_XS", "blk.47.ffn_gate_exps.weight", 3, 0, 2),
    ("IQ4_XS", "token_embd.weight", None, 1000, 2),
    ("Q6_K", "output.weight", None, 1000, 2),
    ("Q8_0", "blk.0.ssm_out.weight", None, 0, 1),
    ("Q5_K", "blk.1.attn_qkv.weight", None, 0, 2),
    ("Q4_K", "blk.0.attn_gate.weight", None, 0, 2),
    ("BF16", "blk.0.ssm_alpha.weight", None, 0, 2),
    ("F16", "blk.1.ple_conv1d.weight", None, 0, 64),
    ("F32", "blk.0.ssm_conv1d.weight", None, 0, 64),
]


def gguf_py_decode(type_name, raw, n_rows):
    try:
        import gguf
        from gguf import quants as gq
    except ImportError:
        return None
    qt = getattr(gguf.GGMLQuantizationType, type_name, None)
    if qt is None or type_name in ("F32", "F16", "BF16", "Q2_0"):
        return None
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, -1)
    return np.asarray(gq.dequantize(arr, qt), dtype=np.float32).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-gguf-py", action="store_true")
    a = ap.parse_args()

    hdr = parse_header(open(a.head, "rb").read())
    by_name = {t.name: t for t in hdr["tensors"]}
    os.makedirs(a.out, exist_ok=True)
    manifest = {"source": a.src, "header": {"version": hdr["version"], "tensors": hdr["n_tensors"],
                                            "data_start": hdr["data_start"]}, "samples": []}
    failures = 0
    for type_name, tname, expert, row0, nrows in SAMPLES:
        t = by_name.get(tname)
        if t is None:
            raise SystemExit("tensor %s not in the header" % tname)
        if t.type_name != type_name:
            raise SystemExit("%s is %s, expected %s" % (tname, t.type_name, type_name))
        row_bytes = t.row_bytes()
        rows_per_slice = t.dims[1] if len(t.dims) > 1 else 1
        if expert is not None and (len(t.dims) != 3 or expert >= t.dims[2]):
            raise SystemExit("%s has no expert %d (dims %s)" % (tname, expert, t.dims))
        if row0 + nrows > rows_per_slice:
            raise SystemExit("%s: rows %d..%d beyond %d" % (tname, row0, row0 + nrows, rows_per_slice))
        rel = (expert or 0) * rows_per_slice * row_bytes + row0 * row_bytes
        abs_off = hdr["data_start"] + t.offset + rel
        raw = read_range(a.src, abs_off, nrows * row_bytes)
        n_el = nrows * t.dims[0]
        mine = dequantize(type_name, raw, n_el)
        entry = {
            "type": type_name, "tensor": tname, "dims_ggml": t.dims, "expert": expert, "row0": row0, "rows": nrows,
            "row_elements": t.dims[0], "row_bytes": row_bytes, "file_offset": abs_off,
        }
        if not a.no_gguf_py:
            theirs = gguf_py_decode(type_name, raw, nrows)
            if theirs is None:
                entry["cross_check"] = "gguf-py does not implement %s (single source: ggml_quants_ref.py)" % type_name
            else:
                diff = np.abs(mine.astype(np.float64) - theirs.astype(np.float64))
                scale = np.maximum(np.abs(theirs.astype(np.float64)), 1e-30)
                entry["cross_check"] = {"gguf_py_max_abs_diff": float(diff.max()),
                                        "gguf_py_max_rel_diff": float((diff / scale).max()),
                                        "bit_identical": bool(np.array_equal(mine.view(np.uint32), theirs.view(np.uint32)))}
                if diff.max() > 1e-5 * max(1.0, float(np.abs(theirs).max())):
                    failures += 1
                    print("CROSS-CHECK FAIL %s %s: max abs diff %g" % (type_name, tname, diff.max()), file=sys.stderr)
        label = "%s__%s%s__r%dx%d" % (type_name, tname.replace(".weight", "").replace(".", "_"),
                                      "" if expert is None else "__e%d" % expert, row0, nrows)
        with open(os.path.join(a.out, label + ".blocks"), "wb") as f:
            f.write(raw)
        with open(os.path.join(a.out, label + ".f32"), "wb") as f:
            f.write(mine.astype("<f4").tobytes())
        entry["label"] = label
        entry["blocks_sha256"] = hashlib.sha256(raw).hexdigest()
        entry["f32_sha256"] = hashlib.sha256(mine.astype("<f4").tobytes()).hexdigest()
        entry["decoded_stats"] = {"min": float(mine.min()), "max": float(mine.max()), "mean": float(mine.mean()),
                                  "std": float(mine.std()), "nonzero_frac": float((mine != 0).mean())}
        manifest["samples"].append(entry)
        print("%-8s %-34s e=%-4s rows %d..%d  %6d B -> %6d floats  cross-check: %s" % (
            type_name, tname, expert, row0, row0 + nrows, len(raw), n_el,
            entry["cross_check"] if isinstance(entry.get("cross_check"), str) else
            ("bit-identical" if entry["cross_check"]["bit_identical"] else
             "max abs diff %.3g" % entry["cross_check"]["gguf_py_max_abs_diff"]) if "cross_check" in entry else "skipped"))
    with open(os.path.join(a.out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    if failures:
        raise SystemExit("%d cross-check failure(s)" % failures)


if __name__ == "__main__":
    sys.exit(main())
