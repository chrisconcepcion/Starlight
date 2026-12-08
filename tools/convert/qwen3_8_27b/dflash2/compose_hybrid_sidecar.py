#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

DEFAULT_TAKE = r"^blk\.\d+\.(attn_q|attn_k|attn_v|ffn_gate|ffn_up|ffn_down)\.weight$"
ROWSPLIT = ("w8g32_f16s", "q4g64_f16s", "q3g64_f16s", "q2g64_f16s")
CHUNK = 16 << 20


class ComposeError(RuntimeError):
    pass


def blob_path(manifest: Path) -> Path:
    return manifest.with_suffix(".bin")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_manifest(path: Path) -> dict:
    m = json.loads(Path(path).read_text())
    if str(m.get("container_rev")) != "1":
        raise ComposeError(f"{path}: container_rev {m.get('container_rev')!r} != 1")
    if "tensors" not in m:
        raise ComposeError(f"{path}: no tensors")
    return m


def tensor_bytes_sha(blob: Path, offset: int, nbytes: int) -> str:
    h = hashlib.sha256()
    with open(blob, "rb") as f:
        f.seek(offset)
        left = nbytes
        while left > 0:
            b = f.read(min(CHUNK, left))
            if not b:
                raise ComposeError(f"{blob}: short read at {offset}+{nbytes}")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def plan(base: dict, low: dict, take: re.Pattern) -> list[tuple[str, str]]:
    bt, lt = base["tensors"], low["tensors"]
    if [t["name"] for t in bt] != [t["name"] for t in lt]:
        raise ComposeError("the two sources do not carry the same tensors in the same order")
    for key in ("source_safetensors", "dflash2_config", "vocab_space", "alignment"):
        if base.get(key) != low.get(key):
            raise ComposeError(f"sources disagree on '{key}': {base.get(key)!r} vs {low.get(key)!r}")
    out: list[tuple[str, str]] = []
    taken = 0
    for b, l in zip(bt, lt):
        name = b["name"]
        if b.get("ne") != l.get("ne") or b.get("elements") != l.get("elements") or b.get("shape") != l.get("shape"):
            raise ComposeError(f"{name}: shape differs between the sources")
        if take.search(name):
            if b["encoding"] not in ROWSPLIT or l["encoding"] not in ROWSPLIT:
                raise ComposeError(f"{name}: --take-regex matches a non row-split row ({b['encoding']}/{l['encoding']})")
            if b["encoding"] == l["encoding"]:
                raise ComposeError(f"{name}: both sources carry '{b['encoding']}' — the take would be a no-op (wrong --lowbit?)")
            out.append((name, "low"))
            taken += 1
        else:
            if b["encoding"] != l["encoding"] or b["bytes"] != l["bytes"]:
                if b["encoding"] not in ROWSPLIT or l["encoding"] not in ROWSPLIT:
                    raise ComposeError(f"{name}: not taken, and the sources disagree on a non-row-split row")
            out.append((name, "base"))
    if taken == 0:
        raise ComposeError("--take-regex matched no tensor")
    return out


def compose(base_json: Path, low_json: Path, out_json: Path, take_regex: str) -> dict:
    base, low = load_manifest(base_json), load_manifest(low_json)
    steps = plan(base, low, re.compile(take_regex))
    align = int(base["alignment"])
    out = {k: copy.deepcopy(v) for k, v in base.items() if k != "tensors"}
    out["tensors"] = []
    src_blob = {"base": blob_path(Path(base_json)), "low": blob_path(Path(low_json))}
    src_tensors = {"base": {t["name"]: t for t in base["tensors"]}, "low": {t["name"]: t for t in low["tensors"]}}
    for name, which in steps:
        b, l = src_tensors["base"][name], src_tensors["low"][name]
        if which == "base" and b["encoding"] == l["encoding"] and b["bytes"] == l["bytes"]:
            if tensor_bytes_sha(src_blob["base"], b["offset"], b["bytes"]) != tensor_bytes_sha(src_blob["low"], l["offset"], l["bytes"]):
                raise ComposeError(f"{name}: not taken, and its payload differs between the sources (different checkpoints?)")
    out_bin = blob_path(Path(out_json))
    cursor = 0
    rows_low, rows_base, per_row_sha = [], [], {}
    tmp_bin = str(out_bin) + ".tmp"
    with open(tmp_bin, "wb") as w, open(src_blob["base"], "rb") as fb, open(src_blob["low"], "rb") as fl:
        files = {"base": fb, "low": fl}
        for name, which in steps:
            t = copy.deepcopy(src_tensors[which][name])
            pad = (-cursor) % align
            if pad:
                w.write(b"\0" * pad)
                cursor += pad
            f = files[which]
            f.seek(t["offset"])
            left, h = t["bytes"], hashlib.sha256()
            while left > 0:
                b = f.read(min(CHUNK, left))
                if not b:
                    raise ComposeError(f"{name}: short read from the {which} blob")
                w.write(b)
                h.update(b)
                left -= len(b)
            t["offset"] = cursor
            cursor += t["bytes"]
            out["tensors"].append(t)
            per_row_sha[name] = h.hexdigest()
            if t["encoding"] in ROWSPLIT:
                (rows_low if which == "low" else rows_base).append(name)
    os.replace(tmp_bin, out_bin)
    low_prov = low.get("provenance_lowbit_real", {})
    out["provenance_hybrid"] = {
        "purpose": "hybrid DFlash2 drafter: rows the engine's Q3 linear route admits stay at the low-bit encoding, the rest at the base encoding",
        "tool": "tools/convert/qwen3_8_27b/dflash2/compose_hybrid_sidecar.py",
        "requantized": False,
        "take_regex": take_regex,
        "base": {"manifest": str(base_json), "manifest_sha256": sha256_file(Path(base_json)), "blob_sha256": sha256_file(src_blob["base"])},
        "lowbit": {"manifest": str(low_json), "manifest_sha256": sha256_file(Path(low_json)), "blob_sha256": sha256_file(src_blob["low"]),
                   "format": low_prov.get("format"), "scale_rule": low_prov.get("scale_rule")},
        "rows_from_lowbit": rows_low,
        "rows_from_base": rows_base,
        "lowbit_rel_rms_of_taken_rows": {n: low_prov.get("rel_rms", {}).get(n) for n in rows_low},
        "row_sha256": per_row_sha,
        "blob_bytes": cursor,
    }
    Path(out_json).write_text(json.dumps(out, indent=1) + "\n")
    return {"rows_low": len(rows_low), "rows_base": len(rows_base), "blob_bytes": cursor, "out": str(out_json)}


def verify(out_json: Path, base_json: Path, low_json: Path) -> dict:
    out, base, low = load_manifest(out_json), load_manifest(base_json), load_manifest(low_json)
    prov = out.get("provenance_hybrid")
    if not prov:
        raise ComposeError("no provenance_hybrid block")
    ob = blob_path(Path(out_json))
    align = int(out["alignment"])
    size = ob.stat().st_size
    src = {"base": ({t["name"]: t for t in base["tensors"]}, blob_path(Path(base_json))),
           "low": ({t["name"]: t for t in low["tensors"]}, blob_path(Path(low_json)))}
    low_rows = set(prov["rows_from_lowbit"])
    prev_end = 0
    n_low = n_base = 0
    for t in out["tensors"]:
        name = t["name"]
        if t["offset"] % align != 0:
            raise ComposeError(f"{name}: offset {t['offset']} not {align}-aligned")
        if t["offset"] < prev_end:
            raise ComposeError(f"{name}: overlaps the previous tensor")
        prev_end = t["offset"] + t["bytes"]
        if prev_end > size:
            raise ComposeError(f"{name}: extends past the blob ({prev_end} > {size})")
        which = "low" if name in low_rows else "base"
        s, sb = src[which]
        st = s[name]
        if t["encoding"] != st["encoding"] or t["bytes"] != st["bytes"]:
            raise ComposeError(f"{name}: encoding/bytes differ from the {which} source")
        if tensor_bytes_sha(ob, t["offset"], t["bytes"]) != tensor_bytes_sha(sb, st["offset"], st["bytes"]):
            raise ComposeError(f"{name}: bytes differ from the {which} source")
        if prov["row_sha256"].get(name) != tensor_bytes_sha(ob, t["offset"], t["bytes"]):
            raise ComposeError(f"{name}: recorded sha256 differs from the blob")
        n_low += 1 if (which == "low" and t["encoding"] in ROWSPLIT) else 0
        n_base += 1 if (which == "base" and t["encoding"] in ROWSPLIT) else 0
    if prev_end != prov["blob_bytes"]:
        raise ComposeError(f"blob tail {prev_end} != recorded {prov['blob_bytes']}")
    return {"rows_low": n_low, "rows_base": n_base, "tensors": len(out["tensors"]), "blob_bytes": size}


def _fake(dirpath: Path, tag: str, enc: str, row_bytes: int, shapes=None, alt_bf16: bool = False) -> Path:
    shapes = shapes or {"blk.0.attn_q.weight": [8, 64], "blk.0.attn_output.weight": [64, 8], "norm.weight": [64]}
    tensors, cursor, blob = [], 0, bytearray()
    for name, shape in shapes.items():
        is_norm = name == "norm.weight"
        nbytes = 128 if is_norm else row_bytes
        pad = (-cursor) % 256
        blob += b"\0" * pad
        cursor += pad
        fill = (7 if alt_bf16 else 5) if is_norm else ord(tag[0])
        blob += bytes([fill]) * nbytes
        n = 1
        for d in shape:
            n *= d
        tensors.append({"name": name, "gguf_type": "BF16", "ne": shape[::-1], "elements": n, "shape": shape,
                        "encoding": "bf16" if is_norm else enc, "offset": cursor, "bytes": nbytes})
        cursor += nbytes
    m = {"container_rev": 1, "source_safetensors": {"sha256": "ab"}, "source_gguf": {"sha256": "ab"},
         "dflash2_config": {"block_count": 1}, "alignment": 256, "tensors": tensors,
         "vocab_space": {"kind": "pruned", "rows": 8}}
    p = dirpath / f"{tag}.sidecar.json"
    p.write_text(json.dumps(m))
    blob_path(p).write_bytes(bytes(blob))
    return p


def selftest() -> int:
    ok = True

    def check(cond: bool, what: str) -> None:
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + what)
        ok = ok and cond

    def refuses(fn, needle: str) -> bool:
        try:
            fn()
        except ComposeError as e:
            return needle in str(e)
        return False

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        base = _fake(d, "q4", "q4g64_f16s", 300)
        low = _fake(d, "q3", "q3g64_f16s", 200)
        take = r"^blk\.\d+\.attn_q\.weight$"
        out = d / "hyb.sidecar.json"
        res = compose(base, low, out, take)
        check(res["rows_low"] == 1 and res["rows_base"] == 1, "one row from the low-bit source, one from the base")
        v = verify(out, base, low)
        check(v["rows_low"] == 1 and v["tensors"] == 3, "verify: every row byte-identical to its source, aligned, in bounds")
        m = json.loads(out.read_text())
        enc = {t["name"]: t["encoding"] for t in m["tensors"]}
        check(enc["blk.0.attn_q.weight"] == "q3g64_f16s" and enc["blk.0.attn_output.weight"] == "q4g64_f16s",
              "taken row is q3, the other stays q4")
        blob = blob_path(out).read_bytes()
        t0 = next(t for t in m["tensors"] if t["name"] == "blk.0.attn_q.weight")
        check(blob[t0["offset"]:t0["offset"] + t0["bytes"]] == bytes([ord("q")]) * 200 and t0["bytes"] == 200,
              "the taken row's payload is the low-bit source's")
        check(refuses(lambda: compose(base, low, d / "x.sidecar.json", r"^nomatch$"), "matched no tensor"),
              "REFUSES a take-regex that matches nothing")
        check(refuses(lambda: compose(base, base, d / "x.sidecar.json", take), "no-op"),
              "REFUSES taking from a source with the same encoding (wrong --lowbit)")
        check(refuses(lambda: compose(base, low, d / "x.sidecar.json", r"^norm\.weight$"), "non row-split"),
              "REFUSES taking a non row-split row")
        other = _fake(d, "o", "q3g64_f16s", 200, shapes={"blk.0.attn_q.weight": [16, 64], "blk.0.attn_output.weight": [64, 8],
                                                          "norm.weight": [64]})
        check(refuses(lambda: compose(base, other, d / "x.sidecar.json", take), "shape differs"),
              "REFUSES sources whose row shapes differ")
        bad_norm = _fake(d, "n", "q3g64_f16s", 200, alt_bf16=True)
        check(refuses(lambda: compose(base, bad_norm, d / "x.sidecar.json", take), "payload differs"),
              "REFUSES sources whose untaken (norm) payloads differ (two different checkpoints)")
        res2 = compose(base, low, d / "y.sidecar.json", take)
        blob_path(d / "y.sidecar.json").write_bytes(blob_path(d / "y.sidecar.json").read_bytes()[:-1] + b"\x63")
        check(refuses(lambda: verify(d / "y.sidecar.json", base, low), "bytes differ") and res2["rows_low"] == 1,
              "verify REFUSES a blob whose bytes were altered after composing")
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base")
    ap.add_argument("--lowbit")
    ap.add_argument("--out")
    ap.add_argument("--take-regex", default=DEFAULT_TAKE)
    ap.add_argument("--verify", metavar="OUT_JSON")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.verify:
        if not (a.base and a.lowbit):
            ap.error("--verify needs --base and --lowbit")
        print(json.dumps(verify(Path(a.verify), Path(a.base), Path(a.lowbit))))
        return 0
    if not (a.base and a.lowbit and a.out):
        ap.error("--base, --lowbit and --out are required")
    if Path(a.out).exists() or blob_path(Path(a.out)).exists():
        ap.error(f"{a.out} (or its .bin) already exists: refusing to overwrite an artifact")
    print(json.dumps(compose(Path(a.base), Path(a.lowbit), Path(a.out), a.take_regex)))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ComposeError as e:
        print(f"compose_hybrid_sidecar: REFUSED: {e}", file=sys.stderr)
        sys.exit(2)
