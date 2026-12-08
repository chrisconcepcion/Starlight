#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

MAGIC = b"STARLT\x00\x02"
LEGACY_MAGIC = bytes.fromhex("4e494e4645520002")
PREFIX = struct.Struct("<8sQ")
PAYLOAD_ALIGNMENT = 4096
TOOL = Path(__file__).parent / "mxfp4_direct_tool"
TARGET = "gate_up"


def md5_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse(path: Path):
    with path.open("rb") as f:
        magic, jlen = PREFIX.unpack(f.read(PREFIX.size))
        if magic not in (MAGIC, LEGACY_MAGIC):
            raise SystemExit(f"{path}: magic {magic!r} is not STARLIGHT v2")
        directory = json.loads(f.read(jlen))
        payload_offset = (PREFIX.size + jlen + PAYLOAD_ALIGNMENT - 1) // PAYLOAD_ALIGNMENT * PAYLOAD_ALIGNMENT
    return directory, payload_offset


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base_path, out_path = Path(args.base), Path(args.out)

    if not TOOL.exists():
        raise SystemExit(f"direct tool missing: {TOOL}")
    directory, payload_offset = parse(base_path)
    base_size = base_path.stat().st_size
    print(f"base: {base_path} md5 {md5_file(base_path)[:8]} size {base_size}", flush=True)
    print(f"identity: {directory['identity']}", flush=True)

    cands = [o for o in directory["objects"]
             if o.get("kind") == "tensor" and o.get("format") == "Q3G64_F16S"
             and o["name"].endswith("/mlp/gate_up")]
    print(f"Q3 gate_up candidates: {len(cands)}", flush=True)

    converted, kept, t0 = 0, 0, time.time()
    by_name_fmt: dict[str, bytes] = {}
    decisions: dict[str, dict] = {}
    with base_path.open("rb") as src:
        for o in cands:
            shape = o["shape"]
            R, C = shape
            src.seek(payload_offset + o["offset"])
            payload = src.read(o["bytes"])
            head = struct.pack("<II", R, C)
            proc = subprocess.run([str(TOOL), "q3"], input=head + payload,
                                  capture_output=True, check=True)
            oob_flag = proc.stdout[0]
            if oob_flag == 0:
                new_payload = proc.stdout[1:]
                codes = R * C // 2
                scale_off = (codes + 255) // 256 * 256
                expect = scale_off + R * C // 16 + 4
                assert len(new_payload) == expect, (len(new_payload), expect)
                decisions[o["name"]] = {"verdict": "mxfp4", "bytes": expect,
                                        "was_q3_bytes": o["bytes"]}
                by_name_fmt[o["name"]] = new_payload
                converted += 1
            else:
                decisions[o["name"]] = {"verdict": "keep-q3"}
                kept += 1
            if (converted + kept) % 8 == 0:
                print(f"  ... {converted + kept}/{len(cands)} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    new_dir = json.loads(json.dumps(directory))
    for o in directory["objects"]:
        if o.get("kind") == "tensor" and o["name"] in by_name_fmt:
            for no in new_dir["objects"]:
                if no["name"] == o["name"] and no.get("kind") == "tensor":
                    no["format"] = "MXFP4"
                    no["layout"] = "blockscale-k16-m128x4-v1"
                    no["bytes"] = len(by_name_fmt[o["name"]])
                    break
    cursor = 0
    for no in new_dir["objects"]:
        if no.get("kind") == "tensor" or "offset" in no:
            align = 1 if no.get("kind") == "resource" else 256
            cursor = (cursor + align - 1) // align * align
            no["offset"] = cursor
            cursor += no["bytes"]
    out_json = json.dumps(new_dir, ensure_ascii=False, separators=(",", ":")).encode()
    with base_path.open("rb") as src, out_path.open("wb") as dst:
        dst.write(PREFIX.pack(MAGIC, len(out_json)))
        dst.write(out_json)
        pad = (PAYLOAD_ALIGNMENT - ((PREFIX.size + len(out_json)) % PAYLOAD_ALIGNMENT)) % PAYLOAD_ALIGNMENT
        dst.write(b"\x00" * pad)
        new_payload_offset = dst.tell()
        assert new_payload_offset % PAYLOAD_ALIGNMENT == 0
        by_name = {o["name"]: o for o in directory["objects"]}
        for no in new_dir["objects"]:
            if "offset" not in no:
                continue
            dst.seek(new_payload_offset + no["offset"])
            if no.get("kind") == "tensor" and no["name"] in by_name_fmt:
                dst.write(by_name_fmt[no["name"]])
            else:
                o = by_name[no["name"]]
                src.seek(payload_offset + o["offset"])
                remaining = o["bytes"]
                while remaining > 0:
                    chunk = src.read(min(1 << 20, remaining))
                    if not chunk:
                        raise SystemExit(f"base underrun at {o['name']}")
                    dst.write(chunk)
                    remaining -= len(chunk)

    vd, _ = parse(out_path)
    fmts: dict[str, int] = {}
    for o in vd["objects"]:
        if o.get("kind") == "tensor":
            fmts[o["format"]] = fmts.get(o["format"], 0) + 1
    base_mxfp4 = sum(1 for o in directory["objects"]
                     if o.get("kind") == "tensor" and o.get("format") == "MXFP4")
    assert fmts.get("MXFP4") == base_mxfp4 + converted, (fmts, base_mxfp4, converted)
    out_size = out_path.stat().st_size
    provenance = {
        "tool": "tools/convert/qwen3_8_27b/gateup_mxfp4_bake.py",
        "base": {"path": str(base_path), "md5": md5_file(base_path), "size": base_size},
        "out": {"path": str(out_path), "md5": md5_file(out_path), "size": out_size},
        "identity": vd["identity"],
        "converted_to_mxfp4": converted,
        "kept_q3": kept,
        "law": "experimental triple-quant lineage (NVFP4->Q3->MXFP4); oob-gated "
               "tensors keep Q3G64; loader routes per-tensor; NOT the main artifact",
        "decisions": decisions,
    }
    prov_path = out_path.with_suffix(".provenance.json")
    prov_path.write_text(json.dumps(provenance, indent=1))
    print(f"out: {out_path} md5 {provenance['out']['md5'][:8]} size {out_size}", flush=True)
    print(f"formats: {fmts}", flush=True)
    print(f"converted {converted} kept-q3 {kept} in {time.time()-t0:.0f}s", flush=True)
    print(f"provenance: {prov_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
