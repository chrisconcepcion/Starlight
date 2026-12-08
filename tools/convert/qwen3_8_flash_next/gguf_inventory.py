#!/usr/bin/env python3
import sys
import re
from collections import OrderedDict, defaultdict

from gguf_reader import R, GGML_TYPES, BLOCK


def main():
    data = open(sys.argv[1], "rb").read()
    fsize = int(sys.argv[2]) if len(sys.argv) > 2 else None
    r = R(data)
    assert data[:4] == b"GGUF"
    r.p = 4
    ver = r.u("I")
    ntens = r.u("Q")
    nkv = r.u("Q")
    print("# GGUF v%d tensors=%d kv=%d" % (ver, ntens, nkv))
    meta = OrderedDict()
    for _ in range(nkv):
        k = r.s()
        t = r.u("I")
        v = r.val(t)
        meta[k] = v
        if isinstance(v, list):
            show = "array[%d] of %s" % (len(v), type(v[0]).__name__ if v else "?")
            if v and not isinstance(v[0], str) and len(v) <= 64:
                show += " " + str(v)
            elif v and isinstance(v[0], str):
                show += " first=" + repr(v[:3]) + " last=" + repr(v[-2:])
            print("KV %s = %s" % (k, show))
        else:
            sv = str(v)
            print("KV %s = %s" % (k, sv if len(sv) < 200 else sv[:200] + "..."))
    tens = []
    for _ in range(ntens):
        name = r.s()
        nd = r.u("I")
        dims = [r.u("Q") for _ in range(nd)]
        ty = r.u("I")
        off = r.u("Q")
        tens.append((name, dims, ty, off))
    data_start_unaligned = r.p
    align = meta.get("general.alignment", 32)
    data_start = (data_start_unaligned + align - 1) // align * align
    print("# tensor table ends at %d, alignment %d, data section starts at %d" % (data_start_unaligned, align, data_start))
    order = sorted(range(len(tens)), key=lambda i: tens[i][3])
    sizes = {}
    for j, i in enumerate(order):
        nxt = tens[order[j + 1]][3] if j + 1 < len(order) else None
        sizes[i] = (nxt - tens[i][3]) if nxt is not None else None
    groups = OrderedDict()
    for i, (name, dims, ty, off) in enumerate(tens):
        pat = re.sub(r"\.(\d+)\.", ".*.", name)
        tn = GGML_TYPES.get(ty, "type%d" % ty)
        key = (pat, tuple(dims), tn)
        g = groups.setdefault(key, {"n": 0, "bytes": 0, "layers": []})
        g["n"] += 1
        sz = sizes[i]
        if sz is None:
            if tn in BLOCK:
                el = 1
                for d in dims: el *= d
                be, bb = BLOCK[tn]
                sz = el // be * bb
            else:
                sz = 0
        g["bytes"] += sz
        m = re.search(r"\.(\d+)\.", name)
        if m: g["layers"].append(int(m.group(1)))
    print("# tensor groups: pattern | dims (ggml order, ne0 first) | type | count | total GiB | layer span")
    tot = 0
    for (pat, dims, tn), g in groups.items():
        tot += g["bytes"]
        ls = g["layers"]
        span = ("%d..%d" % (min(ls), max(ls))) if ls else "-"
        print("%-44s %-22s %-8s n=%-3d %8.3f GiB  layers %s" % (pat, list(dims), tn, g["n"], g["bytes"] / 2**30, span))
    print("# total accounted: %.3f GiB" % (tot / 2**30))
    byt = defaultdict(lambda: [0, 0])
    for (pat, dims, tn), g in groups.items():
        byt[tn][0] += g["n"]
        byt[tn][1] += g["bytes"]
    print("# per type: type | tensors | GiB")
    for tn, (n, b) in sorted(byt.items(), key=lambda kv: -kv[1][1]):
        print("%-8s %5d %9.3f" % (tn, n, b / 2**30))


if __name__ == "__main__":
    main()
