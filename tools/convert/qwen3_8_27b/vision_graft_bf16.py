from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.artifact.container import (
    Artifact,
    ArtifactWriter,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from tools.artifact.layouts import dequantize_row_split
from tools.artifact.payload_census import census as payload_census
from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen3_6.common.conversion import encode_tensor_payload
from tools.convert.qwen3_6.common.inventory import (
    DIRECT_FORMATS,
    build_vision_specs,
)
from tools.convert.qwen3_6.common.recipe import (
    build_vision_recipes,
    materialize_recipe,
    preflight_sources,
    validate_recipe_coverage,
)

TEXT_WIDTH = 5120
REL_RMS_MAX = {"Q4G64_F16S": 0.22, "Q5G64_F16S": 0.09, "Q6G64_F16S": 0.035, "W8G32_F16S": 0.008}
COSINE_MIN = {"Q4G64_F16S": 0.975, "Q5G64_F16S": 0.99, "Q6G64_F16S": 0.998, "W8G32_F16S": 0.9999}


def md5_full(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensors(tensors) -> str:
    h = hashlib.sha256()
    for name, t in tensors:
        h.update(name.encode())
        h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--model-dir", required=True, help="HF dir whose safetensors hold BF16 model.visual.*")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--revision", default="", help="source revision label recorded in provenance")
    args = ap.parse_args()
    t0 = time.perf_counter()
    staging = args.dst + ".partial"
    if os.path.exists(args.dst):
        sys.exit(f"refusing to overwrite existing {args.dst}")

    recipes = build_vision_recipes(TEXT_WIDTH)
    specs = build_vision_specs(TEXT_WIDTH)
    validate_recipe_coverage(recipes, specs)
    spec_by_name = {s.name: s for s in specs}
    recipe_by_name = {r.object_name: r for r in recipes}
    print(f"recipes: {len(recipes)} vision objects (text_width {TEXT_WIDTH})", flush=True)
    pre = preflight_sources(args.model_dir, recipes)
    print(f"source preflight: {pre.source_tensor_count} tensors, shards {pre.source_shard_count}, "
          f"dtypes {pre.source_dtype_counts}", flush=True)
    assert pre.source_dtype_counts == {"BF16": 333}, pre.source_dtype_counts

    base = Artifact.open(args.base)
    identity = base.identity
    base_objs = list(base.objects)
    base_by_name = {o.name: o for o in base_objs}
    for name, spec in spec_by_name.items():
        o = base_by_name.get(name)
        assert isinstance(o, TensorObject), f"base is missing vision object {name}"
        assert (o.format, tuple(o.shape), o.layout) == (spec.format, spec.shape, spec.layout), (
            name, (o.format, o.shape, o.layout), (spec.format, spec.shape, spec.layout))
    base_vision = [o for o in base_objs if o.name.startswith("vision/")]
    assert len(base_vision) == 333 and {o.name for o in base_vision} == set(spec_by_name)
    base_bytes = sum(o.bytes for o in base_objs)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(args.dst))).free
    assert free > 2 * base_bytes + (2 << 30), f"disk too tight: {free/1e9:.1f} GB free, need {2*base_bytes/1e9:.1f} GB + margin"
    print(f"base: {len(base_objs)} objects {base_bytes/1e9:.3f} GB identity {identity.model_id}/{identity.weights_id}; "
          f"disk free {free/1e9:.1f} GB", flush=True)

    pre_census = payload_census(base, prefix="vision/")
    pre_zero_objects = 0
    for o in base_vision:
        view = base.payload(o)
        if not np.frombuffer(view, dtype=np.uint8).any():
            pre_zero_objects += 1
        view.release()
    print(f"base vision census: {len(pre_census.defects)} defective tensors (zero 4 KiB pages), "
          f"{pre_zero_objects} all-zero payloads of {len(base_vision)}", flush=True)

    fresh: dict[str, bytes] = {}
    stats: dict[str, dict] = {}
    source_digest_inputs = []
    with ShardReader(args.model_dir) as reader:
        for i, spec in enumerate(specs):
            weight = materialize_recipe(recipe_by_name[spec.name], reader)
            source_digest_inputs.append((spec.name, weight))
            payload = encode_tensor_payload(weight, spec, "cpu")
            assert len(payload) == base_by_name[spec.name].bytes, (spec.name, len(payload))
            fresh[spec.name] = payload
            source_all_zero = not bool(weight.float().abs().max() > 0)
            stats[spec.name] = {"format": spec.format, "bytes": len(payload), "source_all_zero": source_all_zero}
            if (i + 1) % 60 == 0:
                print(f"... encoded {i + 1}/{len(specs)}", flush=True)
    source_sha = sha256_tensors(source_digest_inputs)
    print(f"encoded {len(fresh)} vision objects in {time.perf_counter() - t0:.0f}s; "
          f"source BF16 sha256 {source_sha[:16]}", flush=True)

    exact = zeroed = partial = 0
    for o in base_vision:
        view = base.payload(o)
        have = np.frombuffer(view, dtype=np.uint8)
        want = np.frombuffer(fresh[o.name], dtype=np.uint8)
        nonzero = have != 0
        assert bool((have[nonzero] == want[nonzero]).all()), \
            f"P3 FAILED: {o.name}: base has non-zero bytes that differ from the BF16 source quantization"
        if bool((have == want).all()):
            exact += 1
        elif not nonzero.any():
            zeroed += 1
        else:
            partial += 1
        del have, want, nonzero
        view.release()
    print(f"P3 OK: base vision = zeroed copy of the fresh tower: {exact} exact, {partial} partially zero "
          f"(truncation boundary), {zeroed} fully zero (of {len(base_vision)})", flush=True)
    stats_summary = {"base_exact": exact, "base_partial": partial, "base_all_zero": zeroed}

    specs_out = []
    for o in base_objs:
        if isinstance(o, TensorObject):
            specs_out.append(TensorSpec(o.name, tuple(o.shape), o.format, o.layout))
        else:
            specs_out.append(ResourceSpec(o.name, o.encoding, o.bytes))
    try:
        writer = ArtifactWriter(staging, identity, specs_out)
        for n, o in enumerate(base_objs, 1):
            if o.name.startswith("vision/"):
                writer.write(o.name, fresh[o.name])
            else:
                view = base.payload(o)
                writer.write(o.name, bytes(view))
                view.release()
            if n % 300 == 0:
                print(f"... wrote {n}/{len(base_objs)}", flush=True)
        writer.finish()
    except BaseException:
        try:
            os.remove(staging)
        except OSError:
            pass
        raise
    print(f"staging written: {os.path.getsize(staging)/1e9:.3f} GB at {time.perf_counter() - t0:.0f}s", flush=True)

    dst = Artifact.open(staging)
    verified = False
    try:
        assert [o.to_json() for o in dst.objects] == [o.to_json() for o in base_objs], "P1 FAILED: directory differs"
        assert dst.identity == identity
        print("P1 OK: directory identical to the base", flush=True)
        compared = 0
        for o in base_objs:
            if o.name.startswith("vision/"):
                continue
            a = base.payload(o)
            b = dst.payload(o)
            same = bytes(a) == bytes(b)
            a.release()
            b.release()
            assert same, f"P2 FAILED: non-vision object differs: {o.name}"
            compared += 1
        print(f"P2 OK: {compared} non-vision objects byte-equal to the base", flush=True)
        worst: dict[str, tuple[float, str]] = {}
        decoded = 0
        with ShardReader(args.model_dir) as reader:
            for spec in specs:
                weight = materialize_recipe(recipe_by_name[spec.name], reader)
                view = dst.payload(spec.name)
                if spec.format in DIRECT_FORMATS:
                    got = torch.frombuffer(bytearray(view), dtype=torch.bfloat16).reshape(weight.shape)
                    assert torch.equal(got.view(torch.int16), weight.to(torch.bfloat16).contiguous().view(torch.int16)), \
                        f"P4 FAILED: direct tensor {spec.name} is not bit-equal to the source"
                else:
                    deq = dequantize_row_split(bytearray(view), spec.format, spec.shape, "cpu").float()
                    ref = weight.float()
                    rel = float((deq - ref).square().sum().sqrt() / ref.square().sum().sqrt().clamp_min(1e-30))
                    cos = float((deq * ref).sum() / (deq.norm() * ref.norm()).clamp_min(1e-30))
                    assert rel <= REL_RMS_MAX[spec.format] and cos >= COSINE_MIN[spec.format], \
                        f"P4 FAILED: {spec.name} [{spec.format}] relRMS {rel:.4f} cos {cos:.5f}"
                    prev = worst.get(spec.format, (0.0, ""))
                    if rel > prev[0]:
                        worst[spec.format] = (rel, spec.name)
                    stats[spec.name].update({"rel_rms": round(rel, 5), "cosine": round(cos, 6)})
                view.release()
                decoded += 1
        print(f"P4 OK: {decoded} vision objects decoded independently; worst relRMS per format: "
              + ", ".join(f"{k} {v[0]:.4f} ({v[1]})" for k, v in sorted(worst.items())), flush=True)
        post = payload_census(dst, prefix="vision/")
        assert post.clean, f"P5 FAILED: payload census defects after graft: {[f.name for f in post.defects][:5]}"
        for o in dst.objects:
            if o.name.startswith("vision/"):
                view = dst.payload(o)
                is_zero = not np.frombuffer(view, dtype=np.uint8).any()
                view.release()
                assert not is_zero or stats[o.name]["source_all_zero"], f"P5 FAILED: {o.name} is all-zero but its source is not"
        full = payload_census(dst)
        assert full.clean, f"P5 FAILED (full artifact): {[f.name for f in full.defects][:5]}"
        print(f"P5 OK: payload census clean on the whole artifact ({full.tensors} tensors; "
              f"pad-row tensors {[f.name for f in full.pad_rows]})", flush=True)
        verified = True
    finally:
        try:
            dst.close()
        except BufferError:
            pass
        if not verified:
            try:
                os.remove(staging)
                print(f"verification failed: removed {staging}", flush=True)
            except OSError:
                pass
    try:
        base.close()
    except BufferError:
        pass

    os.replace(staging, args.dst)
    out_md5 = md5_full(args.dst)
    out_size = os.path.getsize(args.dst)
    print(f"RENAMED -> {args.dst} ({out_size/1e9:.3f} GB, md5 {out_md5})", flush=True)

    provenance = {
        "tool": "tools/convert/qwen3_8_27b/vision_graft_bf16.py",
        "rule": "vision tower re-quantized ONCE from BF16 (golden rule 1); all other objects byte-copied from base",
        "reason": ("the base's vision payload was a truncated copy (268/333 payloads all-zero; "
                   "see tools/artifact/payload_census.py); K37"),
        "base": {"path": args.base, "md5": md5_full(args.base), "size": os.path.getsize(args.base)},
        "source": {
            "dir": str(Path(args.model_dir).resolve()),
            "revision": args.revision,
            "bf16_vision_tensors": 333,
            "bf16_vision_sha256": source_sha,
        },
        "out": {"path": args.dst, "size": out_size, "md5": out_md5},
        "identity": {"model_id": identity.model_id, "weights_id": identity.weights_id},
        "recipe": "tools/convert/qwen3_6/common/recipe.py:build_vision_recipes + inventory.py:build_vision_specs "
                  "(patch Q6G64, qkv/fc1 Q4G64, attn-out/fc2 Q5G64, merger W8G32, biases/norms/pos BF16)",
        "device": "cpu",
        "proofs": {
            "P1_directory_identical": True,
            "P2_non_vision_objects_byte_equal": compared,
            "P3_base_vision_is_zeroed_copy": stats_summary,
            "P4_decode_vs_source_worst_relrms": {k: {"relrms": round(v[0], 5), "tensor": v[1]} for k, v in worst.items()},
            "P5_census_clean": True,
        },
        "base_vision_census": {"defective_tensors": len(pre_census.defects), "all_zero_payloads": pre_zero_objects},
        "seconds": round(time.perf_counter() - t0, 1),
        "tensors": stats,
    }
    prov_path = args.dst.rsplit(".starlight", 1)[0] + ".provenance.json"
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=1)
    print(f"provenance: {prov_path}", flush=True)
    print(f"md5[:8] base={provenance['base']['md5'][:8]} dst={out_md5[:8]} elapsed {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
