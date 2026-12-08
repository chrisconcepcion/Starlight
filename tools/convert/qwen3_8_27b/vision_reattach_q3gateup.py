from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

sys.path.insert(0, "/home/alice/ninfer/worktrees/")
from tools.artifact.container import (
    Artifact,
    ArtifactWriter,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)

REQUIRED_VISION = [("vision/patch_embedding", "Q6G64_F16S", (1152, 1536)),
                   ("vision/patch_embedding_bias", "BF16", (1152,)),
                   ("vision/position_embedding", "BF16", (2304, 1152))]
VISION_LAYERS = 27
for _l in range(VISION_LAYERS):
    _p = f"vision/layers/{_l}/"
    REQUIRED_VISION += [
        (_p + "attention/qkv", "Q4G64_F16S", (3456, 1152)),
        (_p + "attention/qkv_bias", "BF16", (3456,)),
        (_p + "attention/output", "Q5G64_F16S", (1152, 1152)),
        (_p + "attention/output_bias", "BF16", (1152,)),
        (_p + "mlp/fc1", "Q4G64_F16S", (4304, 1152)),
        (_p + "mlp/fc1_bias", "BF16", (4304,)),
        (_p + "mlp/fc2", "Q5G64_F16S", (1152, 4304)),
        (_p + "mlp/fc2_bias", "BF16", (1152,)),
        (_p + "norm1/weight", "BF16", (1152,)),
        (_p + "norm1/bias", "BF16", (1152,)),
        (_p + "norm2/weight", "BF16", (1152,)),
        (_p + "norm2/bias", "BF16", (1152,)),
    ]
REQUIRED_VISION += [
    ("vision/merger/fc1", "W8G32_F16S", (4608, 4608)),
    ("vision/merger/fc1_bias", "BF16", (4608,)),
    ("vision/merger/fc2", "W8G32_F16S", (5120, 4608)),
    ("vision/merger/fc2_bias", "BF16", (5120,)),
    ("vision/merger/norm/weight", "BF16", (1152,)),
    ("vision/merger/norm/bias", "BF16", (1152,)),
]


def md5_short(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def disk_free_bytes(path: str) -> int:
    return shutil.disk_usage(os.path.dirname(os.path.abspath(path)) or ".").free


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--vision-src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--skip-verify", action="store_true",
                    help="(never in the official ladder; debugging only)")
    ap.add_argument("--verify-only", action="store_true",
                    help="staging file already written: verify + rename + manifest only")
    args = ap.parse_args()
    staging = args.dst + ".partial"
    t0 = time.perf_counter()

    if args.verify_only:
        assert os.path.exists(staging), f"no staging file at {staging}"
        total = os.path.getsize(staging)
        with Artifact.open(args.base) as b:
            identity = b.identity
            base_objs = list(b.objects)
        print(f"verify-only: staging {total/1e9:.3f} GB", flush=True)
    else:
        with Artifact.open(args.vision_src) as vs:
            vision_objs = {o.name: o for o in vs.objects if o.name.startswith("vision/")}
            assert len(vision_objs) == 333, len(vision_objs)
            for name, fmt, shape in REQUIRED_VISION:
                o = vision_objs.get(name)
                assert o is not None, f"vision source missing {name}"
                assert o.format == fmt, (name, o.format, fmt)
                assert tuple(o.shape) == shape, (name, tuple(o.shape), shape)
            vision_bytes = sum(o.bytes for o in vision_objs.values())
            print(f"vision source: {len(vision_objs)} objects, {vision_bytes/1e9:.3f} GB "
                  f"(loader-contract shapes verified)", flush=True)

    if not args.verify_only:
        with Artifact.open(args.base) as base:
            assert not [o for o in base.objects if o.name.startswith("vision/")], \
                "base already carries vision objects — nothing to re-attach"
            identity = base.identity
            base_objs = list(base.objects)
            base_bytes = sum(o.bytes for o in base_objs)
            out_bytes_est = base_bytes + vision_bytes
            free = disk_free_bytes(args.dst)
            assert free > out_bytes_est + (1 << 30), \
                f"disk too tight: {free/1e9:.1f} GB free, need ~{out_bytes_est/1e9:.1f} GB + margin"
            print(f"base: {len(base_objs)} objects, {base_bytes/1e9:.3f} GB; "
                  f"out ~{out_bytes_est/1e9:.3f} GB; free {free/1e9:.1f} GB", flush=True)

            specs = []
            for o in base_objs:
                if isinstance(o, TensorObject):
                    specs.append(TensorSpec(o.name, tuple(o.shape), o.format, o.layout))
                else:
                    specs.append(ResourceSpec(o.name, o.encoding, o.bytes))
            for name in sorted(vision_objs):
                o = vision_objs[name]
                if isinstance(o, TensorObject):
                    specs.append(TensorSpec(o.name, tuple(o.shape), o.format, o.layout))
                else:
                    specs.append(ResourceSpec(o.name, o.encoding, o.bytes))

            staging = args.dst + ".partial"
            try:
                writer = ArtifactWriter(staging, identity, specs)
                n = 0
                for o in base_objs:
                    writer.write(o.name, bytes(base.payload(o.name)))
                    n += 1
                    if n % 300 == 0:
                        print(f"... base {n}/{len(base_objs)}", flush=True)
                with Artifact.open(args.vision_src) as vs2:
                    for name in sorted(vision_objs):
                        writer.write(name, bytes(vs2.payload(name)))
                        n += 1
                        if n % 100 == 0:
                            print(f"... +vision {n - len(base_objs)}/333", flush=True)
                writer.finish()
            except BaseException:
                try:
                    os.remove(staging)
                except OSError:
                    pass
                raise
    total = os.path.getsize(staging)
    print(f"FINISH(staging) {staging} {total/1e9:.3f} GB "
          f"elapsed {time.perf_counter() - t0:.0f}s", flush=True)

    assert not (args.verify_only and args.skip_verify), \
        "verify-only + skip-verify would rename an unverified staging file"
    if not args.skip_verify:
        print("verify: full byte-census against both sources...", flush=True)
        with Artifact.open(staging) as dst, Artifact.open(args.base) as base2, \
                Artifact.open(args.vision_src) as vs3:
            vision_count = sum(1 for o in vs3.objects if o.name.startswith("vision/"))
            assert len(dst.objects) == len(base2.objects) + vision_count, \
                (len(dst.objects), len(base2.objects), vision_count)
            compared = 0
            for o in dst.objects:
                src_obj = base2 if not o.name.startswith("vision/") else vs3
                ref = bytes(src_obj.payload(o.name))
                got = bytes(dst.payload(o.name))
                if ref != got:
                    raise AssertionError(f"byte mismatch: {o.name}")
                del ref, got
                compared += 1
                if compared % 200 == 0:
                    print(f"  ... {compared}/{len(dst.objects)} byte-equal", flush=True)
            print(f"verify: {compared} objects byte-equal to their sources", flush=True)
    os.replace(staging, args.dst)
    print(f"RENAMED -> {args.dst}", flush=True)

    manifest = {
        "src": args.base,
        "vision_src": args.vision_src,
        "identity": {"model_id": identity.model_id, "weights_id": identity.weights_id},
        "out_bytes": total,
        "objects": len(specs) if not args.verify_only else len(base_objs) + 333,
        "vision_objects": len(vision_objs),
        "vision_bytes": vision_bytes,
        "rule": "byte-copy passthrough (no requant; source-side law)",
        "seconds": round(time.perf_counter() - t0, 1),
        "tensors": {},
    }
    md5s = {"base": md5_short(args.base), "vision_src": md5_short(args.vision_src),
            "dst": md5_short(args.dst)}
    manifest["md5_8"] = md5s
    with Artifact.open(args.dst) as fin:
        for o in fin.objects:
            row = {"bytes": o.bytes}
            if o.name.startswith("vision/"):
                row["rule"] = ("byte-copy from qwen3_8_27b.starlight (groupwise-int "
                               f"{md5s['vision_src']}): quantized once at source, never requant")
            else:
                row["rule"] = f"byte-copy from base (q3gateup {md5s['base']})"
            manifest["tensors"][o.name] = row
    with open(args.dst + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print("manifest:", args.dst + ".manifest.json", flush=True)
    print(f"md5[:8] base={md5s['base']} vision_src={md5s['vision_src']} dst={md5s['dst']}",
          flush=True)


if __name__ == "__main__":
    main()
