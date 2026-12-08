#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_reader as GR
import ggml_quants_ref as Q

ALIGN = 32
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)


def s(x):
    b = x.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def scalar(t, v):
    return {T_U8: lambda: struct.pack("<B", v), T_I8: lambda: struct.pack("<b", v), T_U16: lambda: struct.pack("<H", v),
            T_I16: lambda: struct.pack("<h", v), T_U32: lambda: struct.pack("<I", v), T_I32: lambda: struct.pack("<i", v),
            T_F32: lambda: struct.pack("<f", v), T_BOOL: lambda: struct.pack("<B", 1 if v else 0), T_STR: lambda: s(v),
            T_U64: lambda: struct.pack("<Q", v), T_I64: lambda: struct.pack("<q", v), T_F64: lambda: struct.pack("<d", v)}[t]()


def array(et, vals):
    body = b"".join(scalar(et, v) if et != T_ARR else v for v in vals)
    return struct.pack("<IQ", et, len(vals)) + body


def kv(key, t, payload):
    return s(key) + struct.pack("<I", t) + payload


def pad(n, a=ALIGN):
    return (n + a - 1) // a * a


def write_shard(path, kvs, tensors):
    infos, blobs, offset, layout = b"", b"", 0, {}
    for name, dims, tid, data in tensors:
        infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", tid, offset)
        layout[name] = (offset, len(data))
        blobs += data + b"\0" * (pad(len(data)) - len(data))
        offset += pad(len(data))
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + infos
    header += b"\0" * (pad(len(header)) - len(header))
    with open(path, "wb") as f:
        f.write(header + blobs)
    return layout


def main():
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=os.path.join(root, "tests", "data", "flash_next"))
    ap.add_argument("--out", default=os.path.join(root, "tests", "data", "flash_next_gguf"))
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.samples, "MANIFEST.json")))
    name_to_id = {v: k for k, v in list(GR.GGML_TYPES.items()) + list(GR.EXTRA_TYPES.items())}

    tensors = []
    for smp in man["samples"]:
        data = open(os.path.join(a.samples, smp["label"] + ".blocks"), "rb").read()
        assert len(data) == smp["rows"] * smp["row_bytes"], smp["label"]
        tensors.append((smp["label"], [smp["row_elements"], smp["rows"]], name_to_id[smp["type"]], data, smp["type"]))
    half = (len(tensors) + 1) // 2
    shards = [tensors[:half], tensors[half:]]

    common_kvs = [kv("general.alignment", T_U32, scalar(T_U32, ALIGN))]
    shard0_kvs = [
        kv("general.architecture", T_STR, scalar(T_STR, "qwen4exp")),
        kv("split.no", T_U16, scalar(T_U16, 0)), kv("split.count", T_U16, scalar(T_U16, 2)),
        kv("split.tensors.count", T_I32, scalar(T_I32, len(tensors))),
        kv("test.u64_array", T_ARR, array(T_U64, [0xFFFFFFFFFFFFFFFF, 0x9E3779B97F4A7C15, 7])),
        kv("test.i8_array", T_ARR, array(T_I8, [-1, -128, 127])),
        kv("test.i32", T_I32, scalar(T_I32, -5)), kv("test.i64", T_I64, scalar(T_I64, -(1 << 62))),
        kv("test.f32", T_F32, scalar(T_F32, 0.5)), kv("test.f64", T_F64, scalar(T_F64, -2.25)),
        kv("test.bool", T_BOOL, scalar(T_BOOL, True)),
        kv("test.strings", T_ARR, array(T_STR, ["a", "bb", "h\u00e9llo"])),
        kv("test.f32_array", T_ARR, array(T_F32, [1.5, -2.5])),
        kv("test.nested", T_ARR, array(T_ARR, [array(T_U32, [1, 2]), array(T_U32, [3])])),
    ]
    shard1_kvs = [kv("split.no", T_U16, scalar(T_U16, 1)), kv("split.count", T_U16, scalar(T_U16, 2))]

    os.makedirs(a.out, exist_ok=True)
    paths = [os.path.join(a.out, "tiny-00001-of-00002.gguf"), os.path.join(a.out, "tiny-00002-of-00002.gguf")]
    expect = {"shards": [os.path.basename(p) for p in paths], "alignment": ALIGN, "tensors": []}
    for si, (path, kvs, group) in enumerate(zip(paths, [common_kvs + shard0_kvs, common_kvs + shard1_kvs], shards)):
        layout = write_shard(path, kvs, [(n, d, t, b) for n, d, t, b, _ in group])
        for n, d, t, b, tn in group:
            expect["tensors"].append({"name": n, "type": tn, "type_id": t, "dims": d, "shard": si, "offset": layout[n][0],
                                      "nbytes": len(b), "golden_f32": n + ".f32", "data_sha256": hashlib.sha256(b).hexdigest()})

    bad = 0
    for si, path in enumerate(paths):
        buf = open(path, "rb").read()
        h = GR.parse_header(buf)
        assert h["version"] == 3 and h["align"] == ALIGN, (path, h["version"], h["align"])
        if si == 0:
            m = h["meta"]
            assert m["test.u64_array"] == [0xFFFFFFFFFFFFFFFF, 0x9E3779B97F4A7C15, 7], m["test.u64_array"]
            assert m["test.i8_array"] == [-1, -128, 127] and m["test.strings"] == ["a", "bb", "h\u00e9llo"], m
            assert m["test.nested"] == [[1, 2], [3]] and abs(m["test.f64"] + 2.25) < 1e-12 and m["test.bool"] is True
        for t in h["tensors"]:
            want = [e for e in expect["tensors"] if e["name"] == t.name][0]
            raw = buf[h["data_start"] + t.offset: h["data_start"] + t.offset + t.nbytes]
            got = Q.dequantize(t.type_name, raw, t.n_elements)
            ref = np.fromfile(os.path.join(a.samples, want["golden_f32"]), dtype=np.float32)
            same = got.shape == ref.shape and np.array_equal(got.view(np.uint32), ref.view(np.uint32))
            bad += not same
            if not same:
                print("MISMATCH", t.name)
    if bad:
        raise SystemExit("%d tensors do not decode to their golden through the written GGUF" % bad)
    expect["meta"] = {"general.architecture": "qwen4exp", "split.count": 2, "split.tensors.count": len(tensors),
                      "test.u64_array": ["0xffffffffffffffff", "0x9e3779b97f4a7c15", "0x7"], "test.i8_array": [-1, -128, 127],
                      "test.i32": -5, "test.i64": -(1 << 62), "test.f32": 0.5, "test.f64": -2.25, "test.bool": True,
                      "test.strings": ["a", "bb", "h\u00e9llo"], "test.f32_array": [1.5, -2.5]}
    with open(os.path.join(a.out, "tiny.json"), "w") as f:
        json.dump(expect, f, indent=1)
    print("wrote %d shards, %d tensors, %d bytes; every tensor decodes to its golden through the Python reader+oracle"
          % (len(paths), len(tensors), sum(os.path.getsize(p) for p in paths)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
