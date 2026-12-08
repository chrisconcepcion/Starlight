#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import struct
import sys

import urllib.request

from huggingface_hub import hf_hub_url


def get(url, headers, start, end):
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (start, end), **headers})
    with urllib.request.urlopen(req, timeout=300) as r:
        if r.status not in (200, 206):
            raise SystemExit("HTTP %d for %s [%d,%d]" % (r.status, url, start, end))
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repo", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--shard", default="model-00018-of-00018.safetensors")
    ap.add_argument("--prefix", default="mtp.")
    a = ap.parse_args()
    out_dir = os.path.dirname(os.path.abspath(a.out))
    if shutil.disk_usage(out_dir).free < 3 << 30:
        raise SystemExit("refusing: %s has < 3 GiB free" % out_dir)
    url = hf_hub_url(a.repo, a.shard)
    headers = {"User-Agent": "starlight-fetch-mtp-head/1"}
    n = struct.unpack("<Q", get(url, headers, 0, 7))[0]
    header = json.loads(get(url, headers, 8, 8 + n - 1))
    meta = header.pop("__metadata__", None)
    base = 8 + n
    pick = {k: v for k, v in header.items() if k.startswith(a.prefix)}
    if not pick:
        raise SystemExit("no tensor with prefix %r in %s" % (a.prefix, a.shard))
    order = sorted(pick, key=lambda k: pick[k]["data_offsets"][0])
    new_header, off = {}, 0
    for k in order:
        b = pick[k]["data_offsets"][1] - pick[k]["data_offsets"][0]
        new_header[k] = {"dtype": pick[k]["dtype"], "shape": pick[k]["shape"], "data_offsets": [off, off + b]}
        off += b
    if meta:
        new_header["__metadata__"] = meta
    hb = json.dumps(new_header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = a.out + ".partial"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for k in order:
            s, e = pick[k]["data_offsets"]
            data = get(url, headers, base + s, base + e - 1)
            assert len(data) == e - s, (k, len(data), e - s)
            f.write(data)
            print("  %-48s %-5s %-16s %10.1f MB" % (k, pick[k]["dtype"], pick[k]["shape"], (e - s) / 1e6), flush=True)
    os.replace(tmp, a.out)
    print("wrote", a.out, os.path.getsize(a.out), "bytes,", len(order), "tensors")


if __name__ == "__main__":
    sys.exit(main())
