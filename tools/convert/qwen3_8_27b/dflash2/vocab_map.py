#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import sys
from pathlib import Path

import numpy as np


def _load(path_or_obj):
    if isinstance(path_or_obj, (str, Path)):
        with open(path_or_obj, "r", encoding="utf-8") as f:
            return json.load(f)
    return path_or_obj


def build_new_to_old(pruned_tokenizer, original_tokenizer, rows: int) -> np.ndarray:
    pruned = _load(pruned_tokenizer)
    orig = _load(original_tokenizer)
    pv, ov = pruned["model"]["vocab"], orig["model"]["vocab"]
    out = np.full(rows, -1, dtype=np.int64)

    last_old = -1
    for tok, new in sorted(pv.items(), key=lambda kv: kv[1]):
        if tok not in ov:
            raise ValueError(f"pruned token {tok!r} (new id {new}) is absent from the original vocab")
        old = ov[tok]
        if new >= rows:
            raise ValueError(f"new id {new} >= rows {rows}")
        if old <= last_old:
            raise ValueError(f"BPE part is not monotone at new id {new}: old {old} <= previous {last_old}")
        last_old = old
        out[new] = old

    orig_added = {a["content"]: a["id"] for a in orig.get("added_tokens", [])}
    for a in pruned.get("added_tokens", []):
        content, new = a["content"], a["id"]
        if content not in orig_added:
            raise ValueError(f"pruned added token {content!r} (id {new}) is absent from the original added tokens")
        if new >= rows:
            raise ValueError(f"added id {new} >= rows {rows}")
        if out[new] != -1:
            raise ValueError(f"added token {content!r} collides at new id {new}")
        out[new] = orig_added[content]

    used = out[out >= 0]
    if len(set(used.tolist())) != len(used):
        raise ValueError("map is not injective")
    return out.astype(np.int32)


def remap_rows(table: np.ndarray, new_to_old: np.ndarray) -> np.ndarray:
    k = table.shape[1]
    out = np.zeros((len(new_to_old), k), dtype=table.dtype)
    ok = new_to_old >= 0
    if int(new_to_old[ok].max()) >= table.shape[0]:
        raise ValueError(f"map references old id {int(new_to_old[ok].max())} >= table rows {table.shape[0]}")
    out[ok] = table[new_to_old[ok]]
    return out


def map_sha256(new_to_old: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(new_to_old.astype("<i4")).tobytes()).hexdigest()


def extract_artifact_tokenizer(artifact: Path) -> bytes:
    with open(artifact, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        start = m.find(b"{")
        depth, i, instr, esc = 0, start, False, False
        while True:
            c = m[i]
            if instr:
                if esc:
                    esc = False
                elif c == 0x5C:
                    esc = True
                elif c == 0x22:
                    instr = False
            else:
                if c == 0x22:
                    instr = True
                elif c == 0x7B:
                    depth += 1
                elif c == 0x7D:
                    depth -= 1
                    if depth == 0:
                        break
            i += 1
        hdr = json.loads(m[start : i + 1])
        obj = next(o for o in hdr["objects"] if o["name"] == "frontend/tokenizer.json")
        k = m.find(b'{"version"', i + 1)
        if k < 0:
            raise ValueError("embedded tokenizer.json not found")
        return bytes(m[k : k + obj["bytes"]])


def selftest() -> int:
    orig = {
        "model": {"vocab": {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}},
        "added_tokens": [{"id": 5, "content": "<s>"}, {"id": 6, "content": "<m>"}],
    }
    pruned = {
        "model": {"vocab": {"a": 0, "c": 1, "e": 2}},
        "added_tokens": [{"id": 3, "content": "<s>"}, {"id": 4, "content": "<m>"}],
    }
    m = build_new_to_old(pruned, orig, rows=8)
    assert m.tolist() == [0, 2, 4, 5, 6, -1, -1, -1], m.tolist()
    table = np.arange(7 * 3, dtype=np.float32).reshape(7, 3)
    r = remap_rows(table, m)
    assert r.shape == (8, 3)
    assert (r[1] == table[2]).all() and (r[3] == table[5]).all() and (r[5] == 0).all()
    for bad_vocab, why in (({"a": 0, "zz": 1}, "absent"), ({"c": 0, "a": 1}, "non-monotone")):
        try:
            build_new_to_old({"model": {"vocab": bad_vocab}, "added_tokens": []}, orig, rows=8)
        except ValueError:
            continue
        print(f"selftest FAIL: {why} tokenizer accepted")
        return 1
    print("selftest PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pruned-tokenizer")
    ap.add_argument("--original-tokenizer")
    ap.add_argument("--rows", type=int, default=141312)
    ap.add_argument("--out")
    ap.add_argument("--extract-artifact-tokenizer", metavar="ARTIFACT")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.extract_artifact_tokenizer:
        blob = extract_artifact_tokenizer(Path(a.extract_artifact_tokenizer))
        Path(a.out).write_bytes(blob)
        print(f"wrote {a.out} ({len(blob)} B, sha256 {hashlib.sha256(blob).hexdigest()})")
        return 0
    if not (a.pruned_tokenizer and a.original_tokenizer and a.out):
        ap.error("--pruned-tokenizer, --original-tokenizer and --out are required")
    m = build_new_to_old(a.pruned_tokenizer, a.original_tokenizer, a.rows)
    np.save(a.out, m)
    n = int((m >= 0).sum())
    moved = int(((m >= 0) & (m != np.arange(len(m)))).sum())
    print(f"rows={len(m)} mapped={n} identity={n - moved} moved={moved} sha256={map_sha256(m)} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
