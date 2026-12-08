#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "docs" / "nvidia" / "donor_imports.json"

DONORS = {
    "igorls": {"path": "/home/alice/refs/igorls_starlight_src", "repo": "igorls/starlight", "license": "Apache-2.0"},
    "starlight6000": {"path": "/home/alice/refs/lkarlslund_starlight6000_src", "repo": "lkarlslund/starlight6000", "license": "Apache-2.0"},
    "infernix": {"path": "/home/alice/refs/wallawalla47_infernix_src", "repo": "wallawalla47/infernix", "license": "Apache-2.0"},
    "strata": {"path": "/home/alice/refs/Niko1221_Strata_src", "repo": "Niko1221/Strata", "license": "MIT"},
    "ignis": {"path": "/home/alice/refs/gpillon_ignis_src", "repo": "gpillon/ignis", "license": "Apache-2.0"},
    "gyro": {"path": "/home/alice/refs/agentionai_gyro_src", "repo": "agentionai-group/agention-gyro (gitlab.com)", "license": "Apache-2.0"},
}

RULES = [
    ("QType::BF16->BF16_CTRL", re.compile(r"QType::BF16\b"), "QType::BF16_CTRL"),
    ("QType::FP32->FP32_CTRL", re.compile(r"QType::FP32\b"), "QType::FP32_CTRL"),
    ("QType::INT32->I32_CTRL", re.compile(r"QType::INT32\b"), "QType::I32_CTRL"),
    ("core/weight.h->core/tensor.h", re.compile(r'#include "core/weight\.h"'), '#include "core/tensor.h"'),
]

COMMENT_EXT = {".h", ".hpp", ".cpp", ".cc", ".cu", ".cuh"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def donor_commit(path: str) -> str:
    return subprocess.run(["git", "-C", path, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()


def load() -> dict:
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"files": {}}


def save(m: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")


def do_import(args: argparse.Namespace) -> int:
    d = DONORS[args.donor]
    commit = donor_commit(d["path"])
    m = load()
    for pair in args.op_map:
        src_rel, _, dst_rel = pair.partition("=")
        dst_rel = dst_rel or (args.prefix + src_rel)
        src = pathlib.Path(d["path"]) / src_rel
        dst = ROOT / dst_rel
        raw = src.read_bytes()
        text = raw.decode("utf-8")
        applied = []
        if not args.no_rules:
            for name, rx, repl in RULES:
                new, n = rx.subn(repl, text)
                if n:
                    applied.append(f"{name} x{n}")
                    text = new
        if not args.no_rules:
            tgt = '#include "core/tensor.h"\n'
            if text.count(tgt) > 1:
                first = text.index(tgt) + len(tgt)
                text = text[:first] + text[first:].replace(tgt, "")
                applied.append("dedupe core/tensor.h include")
        header = ""
        if dst.suffix in COMMENT_EXT:
            header = (f"// Derived from {d['repo']} @{commit} ({d['license']}): {src_rel}\n"
                      f"// Imported by tools/port/donor_import.py; mechanical changes: {', '.join(applied) if applied else 'none'}. "
                      f"Hand edits are listed in docs/nvidia/donor_imports.json via `donor_import.py status`.\n")
        out = (header + text).encode("utf-8")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and not args.force:
            print(f"refuse: {dst_rel} exists (use --force)", file=sys.stderr)
            return 2
        dst.write_bytes(out)
        m["files"][dst_rel] = {
            "donor": args.donor, "repo": d["repo"], "commit": commit, "src": src_rel, "license": d["license"],
            "donor_sha256": sha(raw), "imported_sha256": sha(out), "rules": applied,
        }
        print(f"imported {args.donor}:{src_rel} -> {dst_rel}  [{'; '.join(applied) or 'no mechanical changes'}]")
    save(m)
    return 0


def do_status(_: argparse.Namespace) -> int:
    m = load()
    if not m["files"]:
        print("no donor imports recorded")
        return 0
    rc = 0
    for dst_rel, e in sorted(m["files"].items()):
        p = ROOT / dst_rel
        if not p.exists():
            state = "MISSING"
            rc = 1
        elif sha(p.read_bytes()) == e["imported_sha256"]:
            state = "untouched"
        else:
            state = "edited"
        d = DONORS.get(e["donor"])
        moved = ""
        if d and pathlib.Path(d["path"]).exists():
            cur = donor_commit(d["path"])
            sp = pathlib.Path(d["path"]) / e["src"]
            if cur != e["commit"] and sp.exists() and sha(sp.read_bytes()) != e["donor_sha256"]:
                moved = f"  donor file changed since {e['commit']} (now {cur})"
        print(f"{state:9s} {dst_rel}  <- {e['repo']}@{e['commit']}:{e['src']}{moved}")
        for note in e.get("hand_edits", []):
            print(f"            edit: {note}")
    return rc


def do_note(args: argparse.Namespace) -> int:
    m = load()
    e = m["files"].get(args.path)
    if e is None:
        print(f"{args.path} is not an imported file", file=sys.stderr)
        return 2
    e.setdefault("hand_edits", []).append(args.text)
    save(m)
    print(f"noted on {args.path}: {args.text}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("import")
    pi.add_argument("--donor", required=True, choices=sorted(DONORS))
    pi.add_argument("--op-map", action="append", required=True, help="SRC[=DST], paths relative to the donor / this repo")
    pi.add_argument("--prefix", default="", help="destination prefix for SRC entries without =DST (e.g. third_party/<name>/)")
    pi.add_argument("--no-rules", action="store_true", help="skip the QType/include dialect rules (vendored files keep their own includes)")
    pi.add_argument("--force", action="store_true")
    pi.set_defaults(fn=do_import)
    ps = sub.add_parser("status")
    ps.set_defaults(fn=do_status)
    pn = sub.add_parser("note", help="record WHY an imported file was edited by hand")
    pn.add_argument("path")
    pn.add_argument("text")
    pn.set_defaults(fn=do_note)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
