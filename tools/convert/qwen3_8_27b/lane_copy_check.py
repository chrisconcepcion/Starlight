#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

ALLOWED_PREFIX = ("mtp/", "text/draft_head", "vision/")
ALLOWED_SUFFIX = ("/input_scale_divisor",)


def allowed(name: str) -> bool:
    return name.startswith(ALLOWED_PREFIX) or name.endswith(ALLOWED_SUFFIX)


def md5(m, off, n):
    h, pos = hashlib.md5(), 0
    while pos < n:
        k = min(1 << 26, n - pos)
        h.update(m[off + pos: off + pos + k].tobytes())
        pos += k
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--amd", required=True)
    ap.add_argument("--nv", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B

    pa, pn = Path(a.amd), Path(a.nv)
    da, oa = B.parse_container(pa)
    dn, on = B.parse_container(pn)
    ra = {o["name"]: o for o in da["objects"] if "offset" in o}
    rn = {o["name"]: o for o in dn["objects"] if "offset" in o}
    ma, mn = np.memmap(pa, dtype=np.uint8, mode="r"), np.memmap(pn, dtype=np.uint8, mode="r")
    bad, rows = [], collections.defaultdict(lambda: [0, 0, 0])
    for n in sorted(set(ra) | set(rn)):
        if allowed(n):
            continue
        x, y = ra.get(n), rn.get(n)
        cls = "text/token_embedding" if n == "text/token_embedding" else ("text/output_head" if n == "text/output_head" else (n.split("/")[0] + "/" + (n.split("/")[2] if n.count("/") >= 2 else "")))
        if x is None or y is None:
            bad.append({"name": n, "why": "only in " + ("the AMD file" if y is None else "the CUDA file"), "bytes": (x or y)["bytes"]})
            continue
        r = rows[cls]
        r[0] += 1
        r[1] += x["bytes"]
        sig = lambda o: (o.get("kind"), o.get("format"), tuple(o.get("shape") or []), o.get("bytes"), o.get("layout"))
        if sig(x) != sig(y):
            bad.append({"name": n, "why": "signature differs", "amd": sig(x), "nv": sig(y), "bytes": x["bytes"]})
            r[2] += 1
        elif md5(ma, oa + x["offset"], x["bytes"]) != md5(mn, on + y["offset"], y["bytes"]):
            bad.append({"name": n, "why": "bytes differ", "format": x.get("format"), "bytes": x["bytes"]})
            r[2] += 1
    print("AMD  %s (%d bytes)\nCUDA %s (%d bytes)" % (pa, pa.stat().st_size, pn, pn.stat().st_size))
    print("%-34s %8s %10s %10s" % ("object class (allowed to differ: mtp, draft head, vision)", "objects", "MB", "different"))
    for k, (c, b, d) in sorted(rows.items(), key=lambda kv: -kv[1][1]):
        print("%-34s %8d %10.1f %10d" % (k, c, b / 1e6, d))
    verdict = "PASS" if not bad else "FAIL"
    print("lane_copy_check: %s%s" % (verdict, "" if not bad else " -- %d object(s), %.1f MB: %s" % (len(bad), sum(b["bytes"] for b in bad) / 1e6, ", ".join(b["name"] for b in bad[:6]))))
    if a.json:
        Path(a.json).write_text(json.dumps({"amd": str(pa), "nv": str(pn), "verdict": verdict, "classes": {k: {"objects": v[0], "bytes": v[1], "different": v[2]} for k, v in rows.items()}, "offending": bad}, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
