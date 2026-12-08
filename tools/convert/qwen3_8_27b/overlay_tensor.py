#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="base .starlight artifact")
    ap.add_argument("--donor", required=True, help="donor .starlight artifact")
    ap.add_argument("--tensor", required=True, help="object name to substitute")
    ap.add_argument("--donor-tensor", default=None)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--weights-id", required=True)
    ap.add_argument("--tag", default="scratch-overlay")
    args = ap.parse_args()
    donor_name = args.donor_tensor or args.tensor

    started = time.perf_counter()
    manifest = {
        "tool": "overlay_tensor.py",
        "tag": args.tag,
        "base": args.src,
        "donor": args.donor,
        "tensor": args.tensor,
        "donor_tensor": donor_name,
        "weights_id": args.weights_id,
    }
    with Artifact.open(args.src) as src, Artifact.open(args.donor) as donor:
        s_obj = src.find(args.tensor)
        d_obj = donor.find(donor_name)
        assert tuple(s_obj.shape) == tuple(d_obj.shape), (s_obj.shape, d_obj.shape)
        blob = bytes(donor.payload(donor_name))
        print(f"  swap {args.tensor}: {s_obj.format} -> {d_obj.format} bytes={len(blob)}",
              flush=True)
        manifest["from_format"] = s_obj.format
        manifest["to_format"] = d_obj.format
        manifest["bytes"] = len(blob)
        specs = []
        for o in src.objects:
            if isinstance(o, TensorObject):
                if o.name == args.tensor:
                    specs.append(TensorSpec(name=o.name, shape=tuple(d_obj.shape),
                                            format=d_obj.format, layout=d_obj.layout))
                else:
                    specs.append(TensorSpec(
                        name=o.name, shape=tuple(o.shape), format=o.format, layout=o.layout))
            else:
                specs.append(ResourceSpec(name=o.name, encoding=o.encoding, bytes=o.bytes))
        staging = args.dst + ".partial"
        writer = ArtifactWriter(
            staging, ArtifactIdentity(src.identity.model_id, args.weights_id), specs
        )
        try:
            for o in src.objects:
                if isinstance(o, TensorObject) and o.name == args.tensor:
                    writer.write(o.name, blob)
                elif isinstance(o, TensorObject):
                    writer.write(o.name, bytes(src.payload(o.name)))
                else:
                    writer.write(o.name, bytes(src.payload(o.name)))
            print(f"done in {time.perf_counter() - started:.0f}s")
        finally:
            Path(staging + ".manifest.json").write_text(json.dumps(manifest, indent=1))
        Path(staging).rename(args.dst)
        Path(staging + ".manifest.json").rename(args.dst + ".manifest.json")
        print(f"renamed {staging} -> {args.dst}")


if __name__ == "__main__":
    main()
