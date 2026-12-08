#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--iq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", default="gate_up,down,gdn,attn,head")
    ap.add_argument("--embedding-from-iq", action="store_true", help="also take text/token_embedding from the IQ artifact (same format/layout/shape/bytes required)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    from tools.convert.qwen3_8_27b import iq_overlay as O
    from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B

    base, iq, out = Path(a.base), Path(a.iq), Path(a.out)
    bdir, bpoff = B.parse_container(base)
    idir, ipoff = B.parse_container(iq)
    by_base = {o["name"]: o for o in bdir["objects"]}
    by_iq = {o["name"]: o for o in idir["objects"]}

    kb, ki = B.load_keep_arr(base, bdir, bpoff), B.load_keep_arr(iq, idir, ipoff)
    if not np.array_equal(kb, ki):
        raise SystemExit("iq_graft: the two files carry different P2 keep-sets (%d vs %d rows): the head rows would mean different tokens" % (len(kb), len(ki)))

    suffix = {"gate_up": ("/mlp/gate_up",), "down": ("/mlp/down",), "gdn": ("/gdn/query_key_value_z", "/gdn/output"),
              "attn": ("/attention/query_key_gate_value", "/attention/output"), "head": ("text/output_head",)}
    wanted = {c.strip() for c in a.classes.split(",") if c.strip()}
    if not wanted <= set(suffix):
        raise SystemExit("iq_graft: unknown class in --classes (%s)" % ",".join(sorted(wanted - set(suffix))))

    def in_classes(n: str) -> bool:
        return any(n.endswith(sfx) for c in wanted for sfx in suffix[c])

    take = {}
    for n, o in by_iq.items():
        if o.get("kind") == "tensor" and o.get("format") in O.IQ_BLOCK and in_classes(n):
            b = by_base.get(n)
            if b is None:
                raise SystemExit("iq_graft: %s is an IQ object in the IQ artifact but absent from the base" % n)
            if list(b["shape"]) != list(o["shape"]):
                raise SystemExit("iq_graft: %s has shape %s in the base and %s in the IQ artifact" % (n, b["shape"], o["shape"]))
            take[n] = o
    if not take:
        raise SystemExit("iq_graft: the IQ artifact holds no IQ object")
    if a.embedding_from_iq:
        en = "text/token_embedding"
        eo, eb = by_iq.get(en), by_base.get(en)
        if eo is None or eb is None:
            raise SystemExit("iq_graft: --embedding-from-iq but %s is missing in the %s" % (en, "IQ artifact" if eo is None else "base"))
        for key in ("kind", "shape", "format", "layout", "bytes"):
            if eb.get(key) != eo.get(key):
                raise SystemExit("iq_graft: %s differs in '%s' (base %r, IQ artifact %r): not swappable" % (en, key, eb.get(key), eo.get(key)))
        take[en] = eo

    dropped = set()
    for n in take:
        if n == "text/output_head":
            dropped.add("text/output_head/input_scale_divisor")
            continue
        for obj, comp in O.COMPANION.items():
            if n.endswith("/" + obj):
                dropped.add(n[: -len(obj)] + comp)
    new_dir = json.loads(json.dumps(bdir))
    new_dir["objects"] = [o for o in new_dir["objects"] if o["name"] not in dropped]
    for i, no in enumerate(new_dir["objects"]):
        if no["name"] in take:
            keep_off = no.get("offset")
            new = json.loads(json.dumps(take[no["name"]]))
            if keep_off is not None:
                new["offset"] = keep_off
            new_dir["objects"][i] = new
    bad = O.door_violations(new_dir["objects"])
    if bad:
        raise SystemExit("iq_graft: the new directory breaks the loader's door contract: " + "; ".join(bad))
    cursor = 0
    for no in new_dir["objects"]:
        if "offset" in no:
            align = 1 if no.get("kind") == "resource" else B.OBJ_ALIGN
            cursor = (cursor + align - 1) // align * align
            no["offset"] = cursor
            cursor += no["bytes"]
    out_json = json.dumps(new_dir, ensure_ascii=False, separators=(",", ":")).encode()
    new_poff = (B.PREFIX.size + len(out_json) + B.PAYLOAD_ALIGNMENT - 1) // B.PAYLOAD_ALIGNMENT * B.PAYLOAD_ALIGNMENT
    total = new_poff + cursor
    by_fmt: dict[str, int] = {}
    for o in take.values():
        by_fmt[o["format"]] = by_fmt.get(o["format"], 0) + 1
    print("base %s (%d bytes)\niq   %s (%d bytes)\noutput %d bytes (%+.3f GB vs base); %d object(s) taken from the IQ artifact %s; %d dropped companion object(s); keep-sets equal (%d rows)"
          % (base, base.stat().st_size, iq, iq.stat().st_size, total, (total - base.stat().st_size) / 1e9, len(take), by_fmt, len(dropped), len(kb)))
    if a.dry_run:
        return 0
    free = os.statvfs(out.parent).f_bavail * os.statvfs(out.parent).f_frsize
    if free < total + (2 << 30):
        raise SystemExit("not enough free space for output + 2 GiB margin (disk law: df first)")

    part = Path(str(out) + ".partial")
    mb = np.memmap(base, dtype=np.uint8, mode="r")
    mi = np.memmap(iq, dtype=np.uint8, mode="r")
    t0 = time.time()
    md5s: dict[str, str] = {}
    with part.open("wb") as dst:
        dst.write(B.PREFIX.pack(B.MAGIC, len(out_json)))
        dst.write(out_json)
        dst.truncate(total)
        for no in new_dir["objects"]:
            if "offset" not in no:
                continue
            n = no["name"]
            dst.seek(new_poff + no["offset"])
            if n in take:
                src, src_off = mi, ipoff + by_iq[n]["offset"]
            else:
                src, src_off = mb, bpoff + by_base[n]["offset"]
            remaining, pos = no["bytes"], 0
            h = hashlib.md5() if n in take else None
            while remaining > 0:
                k = min(1 << 22, remaining)
                chunk = src[src_off + pos: src_off + pos + k].tobytes()
                if h is not None:
                    h.update(chunk)
                dst.write(chunk)
                pos += k
                remaining -= k
            if h is not None:
                md5s[n] = h.hexdigest()
                if len(md5s) % 32 == 1:
                    print("  %-52s %-8s %.1f MB  (%.0f s, %d/%d)" % (n, no["format"], no["bytes"] / 1e6, time.time() - t0, len(md5s), len(take)), flush=True)

    pdir, ppoff = B.parse_container(part)
    assert part.stat().st_size == total, (part.stat().st_size, total)
    pm = np.memmap(part, dtype=np.uint8, mode="r")
    for o in pdir["objects"]:
        if "offset" in o:
            align = 1 if o.get("kind") == "resource" else B.OBJ_ALIGN
            assert o["offset"] % align == 0, o["name"]
        n = o["name"]
        if n in take:
            raw = bytes(pm[ppoff + o["offset"]: ppoff + o["offset"] + o["bytes"]])
            if hashlib.md5(raw).hexdigest() != md5s[n] or o["format"] != take[n]["format"]:
                raise SystemExit("BYTE PROOF FAILED %s: the finished file differs from the IQ artifact's object" % n)
    for dn in dropped:
        assert all(o["name"] != dn for o in pdir["objects"]), dn
    fm: dict[str, int] = {}
    for o in pdir["objects"]:
        if o.get("kind") == "tensor":
            fm[o["format"]] = fm.get(o["format"], 0) + 1
    print("formats:", fm, flush=True)
    del pm
    part.rename(out)
    prov = {"tool": "tools/convert/qwen3_8_27b/iq_graft.py", "tool_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "base": {"path": str(base), "size": base.stat().st_size}, "iq_artifact": {"path": str(iq), "size": iq.stat().st_size},
            "out": {"path": str(out), "size": total}, "replaced": len(take), "formats_replaced": by_fmt, "dropped_objects": len(dropped),
            "law": "IQ objects are copied verbatim from the IQ artifact (same blocks, same layouts); every other object is the NVIDIA base's, byte for byte",
            "seconds": round(time.time() - t0, 1), "object_md5": md5s}
    with open(str(out) + ".provenance.json", "w") as f:
        json.dump(prov, f, indent=1)
    print("wrote %s (%.3f GB) in %.0f s; provenance %s.provenance.json" % (out, total / 1e9, time.time() - t0, out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
