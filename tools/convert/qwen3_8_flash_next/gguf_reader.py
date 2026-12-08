#!/usr/bin/env python3
import struct
import urllib.request
from collections import OrderedDict

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}
EXTRA_TYPES = {42: "Q2_0"}

BLOCK = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ1_S": (256, 50), "IQ4_NL": (32, 18),
    "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136), "I8": (1, 1), "I16": (1, 2), "I32": (1, 4),
    "I64": (1, 8), "F64": (1, 8), "IQ1_M": (256, 56),
}
BLOCK_EXTRA = {"Q2_0": (64, 18)}


def type_name(type_id):
    return GGML_TYPES.get(type_id) or EXTRA_TYPES.get(type_id) or "type%d" % type_id


def block_shape(name):
    return BLOCK.get(name) or BLOCK_EXTRA.get(name)


class R:

    def __init__(self, b):
        self.b = b
        self.p = 0

    def u(self, fmt):
        n = struct.calcsize(fmt)
        if self.p + n > len(self.b):
            raise EOFError("truncated at %d" % self.p)
        v = struct.unpack_from("<" + fmt, self.b, self.p)
        self.p += n
        return v[0]

    def s(self):
        n = self.u("Q")
        if self.p + n > len(self.b):
            raise EOFError("truncated string at %d" % self.p)
        v = self.b[self.p:self.p + n].decode("utf-8", "replace")
        self.p += n
        return v

    def val(self, t):
        if t == 0: return self.u("B")
        if t == 1: return self.u("b")
        if t == 2: return self.u("H")
        if t == 3: return self.u("h")
        if t == 4: return self.u("I")
        if t == 5: return self.u("i")
        if t == 6: return self.u("f")
        if t == 7: return bool(self.u("B"))
        if t == 8: return self.s()
        if t == 10: return self.u("Q")
        if t == 11: return self.u("q")
        if t == 12: return self.u("d")
        if t == 9:
            et = self.u("I")
            n = self.u("Q")
            out = []
            for _ in range(n):
                out.append(self.val(et))
            return out
        raise ValueError("bad type %d" % t)


class Tensor:
    def __init__(self, name, dims, type_id, offset):
        self.name = name
        self.dims = dims
        self.type_id = type_id
        self.offset = offset

    @property
    def type_name(self):
        return type_name(self.type_id)

    @property
    def n_elements(self):
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def nbytes(self):
        shape = block_shape(self.type_name)
        if shape is None:
            raise ValueError("unknown block size for %s" % self.type_name)
        el, by = shape
        if self.n_elements % el:
            raise ValueError("%s: %d elements is not a whole number of %d-element blocks" % (self.name, self.n_elements, el))
        return self.n_elements // el * by

    def row_bytes(self):
        el, by = block_shape(self.type_name)
        if self.dims[0] % el:
            raise ValueError("%s: row length %d is not a whole number of %d-element blocks" % (self.name, self.dims[0], el))
        return self.dims[0] // el * by


def parse_header(buf):
    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    r = R(buf)
    r.p = 4
    version = r.u("I")
    n_tensors = r.u("Q")
    n_kv = r.u("Q")
    meta = OrderedDict()
    for _ in range(n_kv):
        k = r.s()
        t = r.u("I")
        meta[k] = r.val(t)
    tensors = []
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u("I")
        dims = [r.u("Q") for _ in range(nd)]
        ty = r.u("I")
        off = r.u("Q")
        tensors.append(Tensor(name, dims, ty, off))
    table_end = r.p
    align = meta.get("general.alignment", 32)
    data_start = (table_end + align - 1) // align * align
    return {"version": version, "n_tensors": n_tensors, "n_kv": n_kv, "meta": meta, "tensors": tensors,
            "table_end": table_end, "align": align, "data_start": data_start}


def read_range(src, start, length):
    if length <= 0:
        return b""
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"Range": "bytes=%d-%d" % (start, start + length - 1)})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        if len(data) != length:
            raise IOError("range read of %d bytes at %d returned %d bytes (server ignored Range?)" % (length, start, len(data)))
        return data
    with open(src, "rb") as f:
        f.seek(start)
        data = f.read(length)
    if len(data) != length:
        raise IOError("short read: %d of %d bytes at %d" % (len(data), length, start))
    return data
