#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from tools.artifact.layouts import row_split_geometry

Q4_TO_Q5_SUFFIXES = ("/gdn/value_z", "/attention/output", "/gdn/output",
                     "/mlp/down", "/attention/gate_value")
Q3_TO_Q4_SUFFIXES = ("/mlp/gate_up",)


def in_set(name: str, suffixes) -> bool:
    return name.startswith("text/layers/") and name.endswith(suffixes)


def f16_halve(words: np.ndarray) -> np.ndarray:
    return (words.astype(np.float32) * 0.5).astype(np.float16)


def upgrade_q4_to_q5(payload: bytes, shape) -> bytes:
    g = row_split_geometry("Q4G64_F16S", shape)
    n, k = shape
    gpr = g.groups_per_row
    buf = np.frombuffer(payload, dtype=np.uint8)
    codes = buf[: n * gpr * 32].reshape(n, gpr, 32).astype(np.int32)
    scales = np.frombuffer(payload[g.scale_offset: g.scale_offset + n * gpr * 2],
                           dtype=np.float16).reshape(n, gpr)
    lo4 = np.where((codes & 0x8) != 0, (codes & 0xF) - 16, codes & 0xF)
    hi4 = np.where((codes & 0x80) != 0, (codes >> 4) - 16, (codes >> 4) & 0xF)
    lo5, hi5 = 2 * lo4, 2 * hi4
    out_codes = ((lo5 & 0xF) | ((hi5 & 0xF) << 4)).astype(np.uint8)
    out_high = np.zeros((n, gpr, 8), dtype=np.uint8)
    vals = np.empty((n, gpr, 64), dtype=np.int32)
    vals[:, :, 0::2] = lo5
    vals[:, :, 1::2] = hi5
    hb = ((vals >> 4) & 1).astype(np.uint8)
    for i in range(64):
        out_high[:, :, i // 8] |= (hb[:, :, i] << (i % 8)).astype(np.uint8)
    out_scales = f16_halve(scales)
    g5 = row_split_geometry("Q5G64_F16S", shape)
    blob = out_codes.tobytes() + out_high.tobytes() + out_scales.tobytes()
    assert len(blob) == g5.payload_bytes, (len(blob), g5.payload_bytes)
    return blob


def upgrade_q3_to_q4(payload: bytes, shape) -> bytes:
    g = row_split_geometry("Q3G64_F16S", shape)
    n, k = shape
    gpr = g.groups_per_row
    buf = np.frombuffer(payload, dtype=np.uint8)
    codes = buf[: n * gpr * 24].reshape(n, gpr, 24).astype(np.int32)
    scales = np.frombuffer(payload[g.scale_offset: g.scale_offset + n * gpr * 2],
                           dtype=np.float16).reshape(n, gpr)
    b = codes.reshape(n, gpr, 8, 3)
    v24 = (b[:, :, :, 0] | (b[:, :, :, 1] << 8) | (b[:, :, :, 2] << 16))
    shifts = (np.arange(8, dtype=np.int32) * 3).reshape(1, 1, 1, 8)
    q = ((v24[:, :, :, None] >> shifts) & 7).reshape(n, gpr, 64)
    v3 = np.where(q >= 4, q - 8, q)
    nib4 = (2 * v3) & 0xF
    out_codes = np.empty((n, gpr, 32), dtype=np.uint8)
    out_codes[:, :, :] = 0
    for i in range(0, 64, 2):
        out_codes[:, :, i // 2] = (nib4[:, :, i] | (nib4[:, :, i + 1] << 4)).astype(np.uint8)
    out_scales = f16_halve(scales)
    g4 = row_split_geometry("Q4G64_F16S", shape)
    blob = out_codes.tobytes() + out_scales.tobytes()
    assert len(blob) == g4.payload_bytes, (len(blob), g4.payload_bytes)
    return blob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--weights-id", required=True)
    ap.add_argument("--tag", default="upgrade-bake")
    ap.add_argument("--swap-tensor", default=None,
                    help="object name to copy verbatim from --donor (diagnostic)")
    ap.add_argument("--donor", default=None)
    ap.add_argument("--donor-tensor", default=None)
    args = ap.parse_args()
    started = time.perf_counter()
    manifest = {"tool": "upgrade_bake.py", "tag": args.tag, "base": args.src,
                "weights_id": args.weights_id, "tensors": {}}
    with Artifact.open(args.src) as src:
        donor = Artifact.open(args.donor) if args.donor else None
        specs = []
        upgrades = {}
        swaps = {}
        if args.swap_tensor:
            assert donor is not None, "--donor required with --swap-tensor"
            swaps[args.swap_tensor] = args.donor_tensor or args.swap_tensor
        for o in src.objects:
            if not isinstance(o, TensorObject):
                specs.append(ResourceSpec(name=o.name, encoding=o.encoding, bytes=o.bytes))
                continue
            fmt, shape, layout = o.format, tuple(o.shape), o.layout
            if o.name in swaps:
                d_obj = donor.find(swaps[o.name])
                assert tuple(d_obj.shape) == shape, (d_obj.shape, shape)
                fmt, layout = d_obj.format, d_obj.layout
                op = None
            elif o.format == "Q4G64_F16S" and in_set(o.name, Q4_TO_Q5_SUFFIXES):
                fmt, op = "Q5G64_F16S", "Q4->Q5-exact"
            elif o.format == "Q3G64_F16S" and in_set(o.name, Q3_TO_Q4_SUFFIXES):
                fmt, op = "Q4G64_F16S", "Q3->Q4-exact"
            else:
                op = None
            if op is not None:
                upgrades[o.name] = op
            specs.append(TensorSpec(name=o.name, shape=shape, format=fmt, layout=layout))
        print(f"  upgrading {len(upgrades)} tensors", flush=True)
        staging = args.dst + ".partial"
        writer = ArtifactWriter(
            staging, ArtifactIdentity(src.identity.model_id, args.weights_id), specs)
        try:
            for o in src.objects:
                if isinstance(o, TensorObject) and o.name in swaps:
                    blob = bytes(donor.payload(swaps[o.name]))
                    manifest["tensors"][o.name] = {
                        "op": "donor-swap", "from": args.donor,
                        "bytes": len(blob)}
                elif isinstance(o, TensorObject) and o.name in upgrades:
                    op = upgrades[o.name]
                    blob = (upgrade_q4_to_q5(bytes(src.payload(o.name)), tuple(o.shape))
                            if op == "Q4->Q5-exact" else
                            upgrade_q3_to_q4(bytes(src.payload(o.name)), tuple(o.shape)))
                    manifest["tensors"][o.name] = {"op": op, "bytes": len(blob)}
                else:
                    blob = bytes(src.payload(o.name))
                writer.write(o.name, blob)
                del blob
            print(f"done in {time.perf_counter() - started:.0f}s")
        finally:
            Path(staging + ".manifest.json").write_text(json.dumps(manifest, indent=1))
        Path(staging).rename(args.dst)
        Path(staging + ".manifest.json").rename(args.dst + ".manifest.json")
        print(f"renamed {staging} -> {args.dst}")


if __name__ == "__main__":
    main()
