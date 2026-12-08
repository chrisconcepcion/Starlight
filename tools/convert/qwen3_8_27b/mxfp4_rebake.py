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

MAGIC = b"STARLT\x00\x02"
LEGACY_MAGIC = bytes.fromhex("4e494e4645520002")
PREFIX = struct.Struct("<8sQ")
PAYLOAD_ALIGNMENT = 4096
TOOL = Path(__file__).parent / "mxfp4_requant_tool"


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
    ap.add_argument("--v2", action="store_true",
                    help="Lane G v2: emit MXFP4V2 (UE8M0 per-32 plane, half size, "
                         "no oob gate) instead of MXFP4")
    args = ap.parse_args()
    base_path, out_path = Path(args.base), Path(args.out)
    out_format = "MXFP4V2" if args.v2 else "MXFP4"
    out_layout = "blockscale-k32-m128x4-v1" if args.v2 else None
    out_weights_id = "mxfp4v2" if args.v2 else "mxfp4"

    if not TOOL.exists():
        raise SystemExit(f"requant tool missing: {TOOL} (see docstring header)")
    directory, payload_offset = parse(base_path)
    base_size = base_path.stat().st_size
    print(f"base: {base_path} md5 {md5_file(base_path)[:8]} size {base_size}")
    print(f"identity: {directory['identity']}")

    nvfp4 = [o for o in directory["objects"]
             if o.get("kind") == "tensor" and o.get("format") == "NVFP4"]
    print(f"NVFP4 tensors: {len(nvfp4)}")

    converted, kept, t0 = 0, 0, time.time()
    with base_path.open("rb") as src, out_path.open("wb") as dst:
        by_name_fmt = {}
        new_dir = json.loads(json.dumps(directory))
        new_dir["identity"] = dict(directory["identity"])
        new_dir["identity"]["weights_id"] = out_weights_id

        decisions = {}
        for o in nvfp4:
            shape = o["shape"]
            if len(shape) != 2 or shape[0] % 128 or shape[1] % 128:
                print(f"  skip (geometry) {o['name']} {shape}")
                kept += 1
                continue
            src.seek(payload_offset + o["offset"])
            payload = src.read(o["bytes"])
            R, C = shape
            codes_bytes = R * C // 2
            scale_off = (codes_bytes + 255) // 256 * 256
            scale_bytes = R * C // 16
            div_off = scale_off + scale_bytes
            head = struct.pack("<IIf", R, C, struct.unpack("<f", payload[div_off:div_off + 4])[0])
            cmd = [str(TOOL)] + (["v2"] if args.v2 else [])
            proc = subprocess.run(cmd, input=head + payload,
                                  capture_output=True, check=True)
            oob_flag = proc.stdout[0]
            if oob_flag == 0:
                new_payload = proc.stdout[1:]
                if args.v2:
                    expect = scale_off + R * C // 32 + 4
                    assert len(new_payload) == expect, (len(new_payload), expect)
                    decisions[o["name"]] = {"verdict": "mxfp4v2", "bytes": expect,
                                            "oob_report": oob_flag}
                else:
                    assert len(new_payload) == o["bytes"], (len(new_payload), o["bytes"])
                    decisions[o["name"]] = {"verdict": "mxfp4", "bytes": o["bytes"]}
                by_name_fmt[o["name"]] = new_payload
                converted += 1
            else:
                decisions[o["name"]] = {"verdict": "keep-nvfp4"}
                kept += 1
            if (converted + kept) % 25 == 0:
                print(f"  ... {converted + kept}/{len(nvfp4)} "
                      f"({time.time() - t0:.0f}s)")

        for o in directory["objects"]:
            if o.get("kind") == "tensor" and o["name"] in by_name_fmt:
                for no in new_dir["objects"]:
                    if no["name"] == o["name"] and no.get("kind") == "tensor":
                        no["format"] = out_format
                        if out_layout is not None:
                            no["layout"] = out_layout
                        if args.v2:
                            no["bytes"] = len(by_name_fmt[o["name"]])
                        break
        if args.v2:
            cursor = 0
            for no in new_dir["objects"]:
                if "offset" in no:
                    align = 1 if no.get("kind") == "resource" else 256
                    cursor = (cursor + align - 1) // align * align
                    no["offset"] = cursor
                    cursor += no["bytes"]

        out_json = json.dumps(new_dir, ensure_ascii=False, separators=(",", ":")).encode()
        dst.write(PREFIX.pack(MAGIC, len(out_json)))
        dst.write(out_json)
        pad = (PAYLOAD_ALIGNMENT - ((PREFIX.size + len(out_json)) % PAYLOAD_ALIGNMENT)) % PAYLOAD_ALIGNMENT
        dst.write(b"\x00" * pad)
        new_payload_offset = dst.tell()
        assert new_payload_offset % PAYLOAD_ALIGNMENT == 0

        for no in new_dir["objects"]:
            if "offset" not in no:
                continue
            o = next(o for o in directory["objects"] if o["name"] == no["name"])
            nbytes = o["bytes"]
            if no.get("kind") == "tensor" and no["name"] in by_name_fmt:
                dst.seek(new_payload_offset + no["offset"])
                dst.write(by_name_fmt[no["name"]])
            else:
                src.seek(payload_offset + o["offset"])
                remaining = nbytes
                dst.seek(new_payload_offset + no["offset"])
                while remaining > 0:
                    chunk = src.read(min(1 << 20, remaining))
                    if not chunk:
                        raise SystemExit(f"base underrun at {o['name']}")
                    dst.write(chunk)
                    remaining -= len(chunk)

    vd, voff = parse(out_path)
    assert vd["identity"]["weights_id"] == out_weights_id
    for o in vd["objects"]:
        if "offset" not in o:
            continue
        align = 1 if o.get("kind") == "resource" else 256
        assert o["offset"] % align == 0, (
            f"object {o['name']} offset {o['offset']} violates {align}-byte alignment")
    fmts = {}
    for o in vd["objects"]:
        if o.get("kind") == "tensor":
            fmts[o["format"]] = fmts.get(o["format"], 0) + 1
            if o["format"] == out_format:
                assert o["name"] in by_name_fmt
    assert fmts.get(out_format) == converted, (fmts.get(out_format), converted)
    out_size = out_path.stat().st_size
    provenance = {
        "tool": "tools/convert/qwen3_8_27b/mxfp4_rebake.py" + (" --v2" if args.v2 else ""),
        "base": {"path": str(base_path), "md5": md5_file(base_path), "size": base_size},
        "out": {"path": str(out_path), "md5": md5_file(out_path), "size": out_size},
        "identity": vd["identity"],
        "converted_to_mxfp4": converted,
        "kept_nvfp4": kept,
        "law": ("v2 UE8M0 per-32 plane (no oob gate; oob counts reported per "
                "tensor); served values identical to v1 plane/shadow paths by "
                "construction (v1/v2 equivalence cell)")
               if args.v2 else
               "byte-identical serving: payload = loader requant output; "
               "oob-gated tensors keep NVFP4 and requant at boot",
        "decisions": decisions,
    }
    prov_path = out_path.with_suffix(".provenance.json")
    prov_path.write_text(json.dumps(provenance, indent=1))
    print(f"out: {out_path} md5 {provenance['out']['md5'][:8]} size {out_size}")
    print(f"formats: {fmts}")
    print(f"provenance: {prov_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
