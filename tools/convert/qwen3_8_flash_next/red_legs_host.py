#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
HDR = "src/ops/kernel/ggml_quant_ref.h"
RDR = "src/artifact/gguf_reader.cpp"
TEST = "tests/test_flash_next_gguf.cpp"

LEGS: list[tuple[str, str, str, str]] = [
    ("iq4nl_low_nibble_twice", HDR, "kKvaluesIq4nl[qs[j] & 0xF]);", "kKvaluesIq4nl[qs[j] >> 4]);"),
    ("iq4xs_scale_high_bits", HDR, "& 3u) << 4)", "& 3u) << 3)"),
    ("iq3xxs_scale_shift", HDR, "aux32 >> 28", "aux32 >> 27"),
    ("iq3xxs_sign_group_width", HDR, "(aux32 >> (7 * l)) & 127u", "(aux32 >> (6 * l)) & 127u"),
    ("iq3s_sign_upper_half", HDR, "sign_of(sg[l], j + 4)", "sign_of(sg[l], j + 3)"),
    ("iq3s_qh_second_index", HDR, "(qh << (7 - 2 * l)) & 256", "(qh << (6 - 2 * l)) & 256"),
    ("iq3s_scale_high_nibble", HDR, "(1 + 2 * (sc >> 4))", "(1 + 2 * (sc & 0xF))"),
    ("iq2s_qh_bits", HDR, "(qhv << (8 - 2 * l)) & 0x300", "(qhv << (7 - 2 * l)) & 0x300"),
    ("iq2s_scale_high_nibble", HDR, "(0.5f + static_cast<float>(sc >> 4))", "(0.5f + static_cast<float>(sc & 0xF))"),
    ("q4k_min_sign", HDR, "static_cast<float>(q[l] & 0xF) - mm1;", "static_cast<float>(q[l] & 0xF) + mm1;"),
    ("q4k_scale_high_bits", HDR, "((q[j - 4] >> 6) << 4)", "((q[j - 4] >> 6) << 3)"),
    ("q5k_fifth_bit", HDR, "((qh[l] & u1) ? 16 : 0)) - mm1", "((qh[l] & u1) ? 8 : 0)) - mm1"),
    ("q6k_zero_point", HDR, "(((qh[l] >> 0) & 3) << 4)) - 32;", "(((qh[l] >> 0) & 3) << 4)) - 31;"),
    ("q6k_scale_index", HDR, "sc[is + 6]", "sc[is + 5]"),
    ("q2_0_zero_point", HDR, "static_cast<float>(code) - 1.0f", "static_cast<float>(code) - 0.0f"),
    ("q8_0_unsigned_codes", HDR, "static_cast<std::int8_t>(b[2 + i])", "static_cast<std::uint8_t>(b[2 + i])"),
    ("fp16_subnormal_exponent", HDR, "(113u - shifts)", "(112u - shifts)"),
    ("bf16_shift", HDR, "static_cast<std::uint32_t>(h) << 16;\n    float f;", "static_cast<std::uint32_t>(h) << 15;\n    float f;"),
    ("type_table_iq3s_block_bytes", HDR, '{21, "IQ3_S", 256, 110}', '{21, "IQ3_S", 256, 109}'),
    ("reader_metadata_count_unguarded", RDR, "if (n_kv > c.remaining() / 12)", "if (false)"),
    ("reader_truncation_ignored", RDR, "} else if (!options.allow_truncated) {", "} else if (false) {"),
    ("reader_duplicate_tensor_allowed", RDR, "if (!seen_names.insert(t.name).second) throw", "if (!seen_names.insert(t.name).second && false) throw"),
    ("reader_split_no_unchecked", RDR, "it->second.u != si) {", "false) {"),
    ("reader_bad_magic_accepted", RDR, "if (c.read<std::uint32_t>() != kMagic)", "if (false && c.read<std::uint32_t>() != kMagic)"),
    ("reader_partial_block_row_accepted", RDR, "if (t.dims[0] % static_cast<std::uint64_t>(ti->block_elems) != 0) {", "if (false) {"),
    ("reader_split_tensor_total_unchecked", RDR, "it->second.u != impl->tensors.size()", "false"),
    ("reader_version_unchecked", RDR, "if (sh.version < 2 || sh.version > 3)", "if (false)"),
]


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def compile_and_run(work: pathlib.Path, shadow_hdr: pathlib.Path | None, reader: pathlib.Path, scope: bool) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    exe = work / "t"
    cmd = ["g++", "-std=c++20", "-O1", "-ffp-contract=off"]
    if shadow_hdr is not None:
        cmd += ["-I", str(shadow_hdr)]
    cmd += ["-I", str(ROOT / "src"), "-I", str(ROOT / "third_party"), f"-DSTARLIGHT_SOURCE_DIR=\"{ROOT}\"",
            str(ROOT / TEST), str(reader), "-o", str(exe)]
    pre = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=3G", "-p", "MemoryHigh=2500M"] if scope else []
    cc = subprocess.run(pre + ["nice", "-n", "10"] + cmd, capture_output=True, text=True)
    if cc.returncode != 0:
        return {"built": False, "build_error": cc.stderr[-600:]}
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    lines = (run.stdout + run.stderr).strip().splitlines()
    fails = [l for l in lines if "FAIL" in l or "fail" in l.lower()]
    return {"built": True, "exit": run.returncode, "summary": lines[-1] if lines else "", "first_fail": fails[0][:200] if fails else ""}


def run_leg(tmp: pathlib.Path, leg, scope: bool) -> dict:
    name, rel, old, new = leg
    text = (ROOT / rel).read_text()
    n = text.count(old)
    assert n == 1, f"{name}: pattern occurs {n} times in {rel} (must be exactly 1): {old!r}"
    work = tmp / name
    shadow = work / "shadow"
    reader = ROOT / RDR
    shadow_hdr = None
    if rel == HDR:
        (shadow / "ops" / "kernel").mkdir(parents=True, exist_ok=True)
        (shadow / "ops" / "kernel" / "ggml_quant_ref.h").write_text(text.replace(old, new))
        shadow_hdr = shadow
    else:
        work.mkdir(parents=True, exist_ok=True)
        reader = work / "gguf_reader_red.cpp"
        reader.write_text(text.replace(old, new))
    res = compile_and_run(work, shadow_hdr, reader, scope)
    res["leg"] = name
    res["red"] = bool(res.get("built") and res.get("exit", 0) != 0)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--no-scope", action="store_true", help="do not wrap compiles in a systemd-run memory cap")
    args = ap.parse_args()
    scope = (not args.no_scope) and shutil.which("systemd-run") is not None
    legs = [l for l in LEGS if not args.only or l[0] in args.only.split(",")]
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="nv_p1_red_") as td:
        tmp = pathlib.Path(td)
        base = compile_and_run(tmp / "baseline", None, ROOT / RDR, scope)
        print(f"baseline (untouched tree): built={base.get('built')} exit={base.get('exit')} :: {base.get('summary', base.get('build_error', ''))}")
        if not base.get("built") or base.get("exit") != 0:
            print("baseline must be GREEN before any RED leg means anything", file=sys.stderr)
            return 2
        results = []
        with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            for r in ex.map(lambda l: run_leg(tmp, l, scope), legs):
                results.append(r)
                tag = "RED  " if r["red"] else ("BUILD-ERR" if not r.get("built") else "SURVIVED")
                print(f"  {tag:9s} {r['leg']:38s} {r.get('first_fail') or r.get('build_error', '')[:120]}")
    survived = [r["leg"] for r in results if not r["red"]]
    print(f"RESULT: {len(results) - len(survived)}/{len(results)} legs RED, survived/unbuilt: {survived or 'none'} ({time.time() - t0:.0f} s)")
    if args.out:
        receipt = {
            "test_sha16": sha(ROOT / TEST), "header_sha16": sha(ROOT / HDR), "reader_sha16": sha(ROOT / RDR),
            "baseline": base, "legs": results,
        }
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(receipt, indent=1))
        print("receipt:", args.out)
    return 0 if not survived else 1


if __name__ == "__main__":
    sys.exit(main())
