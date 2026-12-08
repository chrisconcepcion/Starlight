from __future__ import annotations

import argparse
import os
import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceObject,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from tools.artifact.layouts import (
    decode_row_split_codes,
    dequantize_row_split,
    encode_row_split,
    row_split_geometry,
    split_row_planes,
)
from tools.artifact.numeric import QUANT_FORMATS, QuantFormat
from tools.convert.qwen3_8_27b.convert_iq3 import (
    LLAMA_TO_FORMAT,
    parse_recipe,
    quantize_rowsplit,
)

CHUNK_ROWS = 4096
SAMPLE_ROWS = 256

RECIPE_TO_BINDER: dict[str, tuple[str, ...]] = {
    "ffn_gate.weight": ("mlp/gate_up",),
    "ffn_up.weight": ("mlp/gate_up",),
    "ffn_down.weight": ("mlp/down",),
    "attn_q.weight": ("attention/query_key",),
    "attn_k.weight": ("attention/query_key",),
    "attn_v.weight": ("attention/query_key",),
    "attn_output.weight": ("attention/output",),
    "attn_qkv.weight": ("attention/query_key",),
    "attn_gate.weight": ("attention/gate_value",),
    "ssm_out.weight": ("gdn/output",),
    "ssm_alpha.weight": ("gdn/a_projection",),
    "ssm_beta.weight": ("gdn/b_projection",),
    "token_embd.weight": ("text/token_embedding",),
    "output.weight": ("text/output_head",),
    "eh_proj.weight": ("mtp/input_projection",),
}

TIER_PINNED: dict[str, str] = {
}


@dataclass(frozen=True)
class Decision:
    name: str
    src_format: str
    dst_format: str
    method: str
    reason: str


def rel_name(binder_name: str) -> str:
    if binder_name.startswith("text/layers/"):
        rest = binder_name.split("/", 3)
        return rest[3] if len(rest) == 4 else binder_name
    if binder_name.startswith("mtp/layer/"):
        return binder_name[len("mtp/layer/") :]
    return binder_name


def resolve_rule(binder_name: str, recipe: dict[str, QuantFormat]) -> tuple[str, QuantFormat] | None:
    rel = rel_name(binder_name)
    best: tuple[int, str, QuantFormat] | None = None
    for key, fmt in recipe.items():
        targets = RECIPE_TO_BINDER.get(key)
        if targets is None:
            raise KeyError(
                f"recipe key {key!r} has no RECIPE_TO_BINDER entry; add the "
                "translation before baking (never drop a recipe line silently)"
            )
        hit = any(t == binder_name or binder_name.endswith("/" + t) or t == rel for t in targets)
        if hit and (best is None or len(key) > best[0]):
            best = (len(key), key, fmt)
    return (best[1], best[2]) if best else None


def decide(obj: TensorObject, recipe: dict[str, QuantFormat]) -> Decision:
    if obj.name.startswith("vision/"):
        return Decision(
            obj.name, obj.format, obj.format, "copy",
            "vision tower: outside llama-recipe scope (tier default underneath)",
        )
    if obj.name.startswith("mtp/") and not os.environ.get("STARLIGHT_BAKE_MTP_REQUANT"):
        return Decision(obj.name, obj.format, obj.format, "copy",
                        "mtp draft: outside llama-recipe scope (tier class underneath)")
    hit = resolve_rule(obj.name, recipe)
    if hit is None:
        return Decision(obj.name, obj.format, obj.format, "copy", "no recipe rule: tier default underneath")
    key, fmt = hit
    pin = TIER_PINNED.get(obj.name) or TIER_PINNED.get(rel_name(obj.name))
    if pin is not None:
        return Decision(obj.name, obj.format, obj.format, "gate-copy", f"{key}: {pin}")
    if fmt.name == obj.format:
        return Decision(obj.name, obj.format, obj.format, "copy", f"{key}: recipe target == tier format")
    return Decision(obj.name, obj.format, fmt.name, "requant", f"{key}")


def requant_stream(
    payload: bytes | memoryview,
    src_fmt: str,
    dst_fmt: QuantFormat,
    shape: tuple[int, int],
) -> tuple[bytes, float]:
    n, k = shape
    if src_fmt == "BF16":
        w = torch.frombuffer(bytearray(payload), dtype=torch.bfloat16).reshape(n, k)
        code_chunks_b: list[torch.Tensor] = []
        scale_chunks_b: list[torch.Tensor] = []
        sample_cos_b: float | None = None
        for r0 in range(0, n, CHUNK_ROWS):
            rows = min(CHUNK_ROWS, n - r0)
            x = w[r0 : r0 + rows].float()
            if sample_cos_b is None:
                a = x[:SAMPLE_ROWS].reshape(-1).double()
            qt = quantize_rowsplit(x, dst_fmt)
            if sample_cos_b is None:
                b = (
                    qt.codes[:SAMPLE_ROWS].double() * qt.scales[:SAMPLE_ROWS].double().unsqueeze(-1)
                ).reshape(-1)
                sample_cos_b = float((a @ b) / (a.norm() * b.norm() + 1e-12))
            code_chunks_b.append(qt.codes)
            scale_chunks_b.append(qt.scales)
            del x, qt
        blob = encode_row_split(torch.cat(code_chunks_b), torch.cat(scale_chunks_b), dst_fmt, shape)
        return blob, sample_cos_b
    src_spec = QUANT_FORMATS[src_fmt]
    if k % dst_fmt.group_size:
        raise ValueError(f"{shape}: K not divisible by {dst_fmt.group_size}")
    geom = row_split_geometry(src_spec, shape)
    code_chunks: list[torch.Tensor] = []
    scale_chunks: list[torch.Tensor] = []
    sample_cos: float | None = None
    for r0 in range(0, n, CHUNK_ROWS):
        rows = min(CHUNK_ROWS, n - r0)
        planes = split_row_planes(payload, geom, r0, rows)
        x = dequantize_row_split(planes, src_spec, (rows, k), dtype=torch.float32)
        if sample_cos is None:
            a = x[:SAMPLE_ROWS].reshape(-1).double()
        qt = quantize_rowsplit(x, dst_fmt)
        if sample_cos is None:
            b = (
                qt.codes[:SAMPLE_ROWS].double() * qt.scales[:SAMPLE_ROWS].double().unsqueeze(-1)
            ).reshape(-1)
            sample_cos = float((a @ b) / (a.norm() * b.norm() + 1e-12))
        code_chunks.append(qt.codes)
        scale_chunks.append(qt.scales)
        del x, qt, planes
    all_codes = torch.cat(code_chunks, dim=0)
    all_scales = torch.cat(scale_chunks, dim=0)
    blob = encode_row_split(all_codes, all_scales, dst_fmt, shape)
    del all_codes, all_scales, code_chunks, scale_chunks
    return blob, sample_cos


def bake(
    src_path: str,
    dst_path: str,
    recipe_path: str,
    weights_id: str = "NEW groupwise-user-recipe-src@017b9c7a"
) -> list[Decision]:
    recipe = parse_recipe(recipe_path)
    print(f"recipe: {len(recipe)} rules from {recipe_path}")
    for key, fmt in recipe.items():
        print(f"  {key} -> {fmt.name}")
    manifest: dict[str, object] = {
        "recipe_path": recipe_path,
        "recipe": {k: v.name for k, v in recipe.items()},
        "base": src_path,
        "weights_id": weights_id,
        "tensors": {},
    }
    started = time.perf_counter()
    with Artifact.open(src_path) as src:
        plan: list[tuple[TensorObject | ResourceObject, TensorSpec | ResourceSpec, Decision]] = []
        for obj in src.objects:
            if isinstance(obj, ResourceObject):
                plan.append(
                    (
                        obj,
                        ResourceSpec(name=obj.name, encoding=obj.encoding, bytes=obj.bytes),
                        Decision(obj.name, "-", "-", "resource", "frontend/provenance passthrough"),
                    )
                )
                continue
            d = decide(obj, recipe)
            spec = TensorSpec(
                name=obj.name,
                shape=tuple(obj.shape),
                format=d.dst_format,
                layout=obj.layout if d.method != "requant" else "row-split-k128-v1",
            )
            plan.append((obj, spec, d))
            manifest["tensors"][obj.name] = {
                "src": d.src_format,
                "dst": d.dst_format,
                "method": d.method,
                "rule": d.reason,
            }
        decisions = [d for (_, _, d) in plan]
        specs = [spec for (_, spec, _) in plan]
        Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
        writer = ArtifactWriter(
            dst_path,
            ArtifactIdentity(src.identity.model_id, weights_id),
            specs,
        )
        n_requant = 0
        try:
            for i, (obj, spec, d) in enumerate(plan):
                if d.method == "resource":
                    writer.write(obj.name, bytes(src.payload(obj.name)))
                elif d.method == "requant":
                    payload = src.payload(obj.name)
                    blob, cos = requant_stream(
                        payload, d.src_format, QUANT_FORMATS[d.dst_format], tuple(obj.shape)
                    )
                    del payload
                    writer.write(obj.name, blob)
                    del blob
                    n_requant += 1
                    manifest["tensors"][obj.name]["sample_cos"] = cos
                    print(
                        f"  [{i + 1}/{len(plan)}] REQUANT {obj.name} "
                        f"{d.src_format}->{d.dst_format} cos={cos:.5f}",
                        flush=True,
                    )
                else:
                    writer.write(obj.name, bytes(src.payload(obj.name)))
                    if d.method == "gate-copy":
                        print(
                            f"  [{i + 1}/{len(plan)}] PINNED {obj.name} "
                            f"kept {d.src_format} ({d.reason})",
                            flush=True,
                        )
                if (i + 1) % 200 == 0:
                    print(f"  wrote {i + 1}/{len(plan)} objects", flush=True)
                    if (i + 1) % 200 == 0:
                        os.sync()
                        try:
                            fd = os.open(dst_path, os.O_RDONLY)
                            try:
                                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                            finally:
                                os.close(fd)
                        except OSError:
                            pass
                        time.sleep(0.3)
            writer.finish()
        finally:
            writer.close()
    out = Path(dst_path)
    manifest["output"] = str(out)
    manifest["output_bytes"] = out.stat().st_size
    manifest["elapsed_seconds"] = time.perf_counter() - started
    manifest["n_requant"] = n_requant
    manifest["base_bytes"] = Path(src_path).stat().st_size
    with open(str(out) + ".manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    formats: dict[str, int] = {}
    for d in decisions:
        if d.method != "resource":
            formats[d.dst_format] = formats.get(d.dst_format, 0) + 1
    print(f"bake: {len(decisions)} objects, {n_requant} requantized -> {out}")
    print(f"  formats: {dict(sorted(formats.items()))}")
    by_method: dict[str, int] = {}
    for d in decisions:
        by_method[d.method] = by_method.get(d.method, 0) + 1
    print(f"  methods: {dict(sorted(by_method.items()))}")
    print(f"  bytes: {manifest['base_bytes']} -> {manifest['output_bytes']}")
    print(f"  elapsed: {manifest['elapsed_seconds']:.1f}s; manifest={out}.manifest.json")
    return decisions


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def selftest(src_path: str, recipe_path: str) -> None:
    print("=== convert_recipe self-test ===")
    recipe = parse_recipe(recipe_path)
    print(f"(a) recipe parse: {len(recipe)} rules")
    expected = {
        "ffn_gate.weight": "Q4G64_F16S",
        "ffn_up.weight": "Q4G64_F16S",
        "ffn_down.weight": "Q4G64_F16S",
        "attn_q.weight": "Q4G64_F16S",
        "attn_k.weight": "Q4G64_F16S",
        "attn_v.weight": "Q4G64_F16S",
        "attn_output.weight": "Q4G64_F16S",
        "attn_qkv.weight": "Q3G64_F16S",
        "attn_gate.weight": "Q3G64_F16S",
        "ssm_out.weight": "Q4G64_F16S",
        "ssm_alpha.weight": "Q4G64_F16S",
        "ssm_beta.weight": "Q4G64_F16S",
        "token_embd.weight": "Q2G64_F16S",
        "output.weight": "Q5G64_F16S",
    }
    assert len(recipe) == 14, f"expected 14 recipe rules, got {len(recipe)}"
    for key, want in expected.items():
        assert key in recipe, f"missing recipe line {key}"
        assert recipe[key].name == want, f"{key}: {recipe[key].name} != {want}"
    print("    14/14 lines parse to the expected formats OK")

    probes = [
        ("text/layers/0/mlp/gate_up", "Q4G64_F16S", "copy", "Q4G64_F16S"),
        ("text/layers/0/mlp/down", "Q3G64_F16S", "requant", "Q4G64_F16S"),
        ("vision/layers/2/mlp/fc1", "Q4G64_F16S", "copy", "Q4G64_F16S"),
        ("text/layers/3/attention/query_key", "Q4G64_F16S", "requant", "Q3G64_F16S"),
        ("text/layers/3/attention/gate_value", "Q5G64_F16S", "requant", "Q3G64_F16S"),
        ("text/layers/3/attention/output", "Q3G64_F16S", "requant", "Q4G64_F16S"),
        ("text/layers/0/gdn/output", "Q3G64_F16S", "requant", "Q4G64_F16S"),
        ("text/layers/0/gdn/a_projection", "BF16", "requant", "Q4G64_F16S"),
        ("text/layers/0/gdn/b_projection", "BF16", "requant", "Q4G64_F16S"),
        ("text/layers/0/gdn/query_key", "Q2G64_F16S", "copy", "Q2G64_F16S"),
        ("text/layers/0/gdn/value_z", "Q2G64_F16S", "copy", "Q2G64_F16S"),
        ("text/token_embedding", "Q3G64_F16S", "requant", "Q2G64_F16S"),
        ("text/output_head", "W8G32_F16S", "requant", "Q5G64_F16S"),
        ("mtp/input_projection", "W8G32_F16S", "copy", "W8G32_F16S"),
        ("mtp/layer/mlp/gate_up", "W8G32_F16S", "copy", "W8G32_F16S"),
        ("mtp/layer/mlp/down", "W8G32_F16S", "copy", "W8G32_F16S"),
        ("mtp/layer/attention/output", "W8G32_F16S", "copy", "W8G32_F16S"),
        ("text/layers/0/input_norm", "BF16", "copy", "BF16"),
        ("vision/layers/0/attention/output", "Q5G64_F16S", "copy", "Q5G64_F16S"),
        ("vision/layers/0/mlp/fc1", "Q4G64_F16S", "copy", "Q4G64_F16S"),
    ]
    print(f"(b) resolution table: {len(probes)} probes")
    for name, base_fmt, method, dst in probes:
        obj = TensorObject(
            name=name, shape=(16, 5120), format=base_fmt, layout="row-split-k128-v1",
            offset=0, bytes=1,
        )
        d = decide(obj, recipe)
        assert d.method == method and d.dst_format == dst, (
            f"{name}: got {d.method}/{d.dst_format}, want {method}/{dst}"
        )
        print(f"    {name}: {base_fmt} -> {d.dst_format} [{d.method}] OK")
    if src_path:
        with Artifact.open(src_path) as src:
            by_name = {obj.name: obj for obj in src.objects}
            for name, base_fmt, method, dst in probes:
                obj = by_name.get(name)
                assert obj is not None, f"probe {name} missing from base artifact"
                assert obj.format == base_fmt, (
                    f"{name}: base artifact format {obj.format} != probe {base_fmt}"
                )
        print("    all probe base-formats match the real base artifact OK")

    print("(c) per-format round-trip on real tier tensor slices")
    cases = [
        ("text/layers/0/mlp/down", "Q4G64_F16S"),
        ("text/layers/3/attention/output", "Q3G64_F16S"),
        ("text/token_embedding", "Q2G64_F16S"),
        ("text/output_head", "Q5G64_F16S"),
    ]
    torch.manual_seed(0)
    with Artifact.open(src_path) as src:
        for binder, dst_name in cases:
            obj = src.find(binder)
            n, k = int(obj.shape[0]), int(obj.shape[1])
            rows = 512 if binder == "text/token_embedding" else 128
            src_spec = QUANT_FORMATS[obj.format]
            dst_spec = QUANT_FORMATS[dst_name]
            geom = row_split_geometry(src_spec, obj.shape)
            payload = src.payload(obj)
            planes = split_row_planes(payload, geom, 0, rows)
            x = dequantize_row_split(planes, src_spec, (rows, k), dtype=torch.float32)
            del planes, payload
            qt = quantize_rowsplit(x, dst_spec)
            payload = encode_row_split(qt.codes, qt.scales, dst_spec, (rows, k))
            d_scales, d_codes = decode_row_split_codes(payload, dst_spec, (rows, k))
            assert int((d_codes.int() != qt.codes.int()).sum()) == 0, f"{dst_name}: code mismatch"
            recon = dequantize_row_split(payload, dst_spec, (rows, k))
            nan = int(torch.isnan(recon).sum())
            cos = _cosine(x, recon)
            err = (recon - x)
            relsse = float((err * err).sum() / (x * x).sum() + 1e-30)
            assert nan == 0, f"{dst_name}: {nan} NaNs in dequant"
            threshold = 0.75 if dst_name == "Q2G64_F16S" else 0.95
            assert cos > threshold, f"{dst_name}: cosine {cos:.5f} below {threshold}"
            print(
                f"    {binder} [{obj.format}] -> {dst_name}: rows={rows} k={k} "
                f"bytes={len(payload)} code_roundtrip=OK nan=0 "
                f"cosine={cos:.5f} relSSE={relsse:.5f} OK"
            )
    print("OK: convert_recipe self-test (recipe parse + resolution + per-format round-trip)")


def verify(src_path: str, dst_path: str, samples: int, seed: int = 0) -> None:
    manifest_path = Path(str(dst_path) + ".manifest.json")
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    retiered = [
        (name, info) for name, info in manifest["tensors"].items()
        if info["method"] == "requant"
    ]
    rng = torch.Generator().manual_seed(seed)
    picks = [
        retiered[i]
        for i in torch.randperm(len(retiered), generator=rng)[:samples].tolist()
    ]
    worst = 1.0
    print(f"=== verify: {len(picks)}/{len(retiered)} retiered tensors spot-decoded ===")
    with Artifact.open(src_path) as base, Artifact.open(dst_path) as dst:
        for name, info in picks:
            b_obj, d_obj = base.find(name), dst.find(name)
            n, k = int(b_obj.shape[0]), int(b_obj.shape[1])
            r0 = int(torch.randint(0, max(1, n - CHUNK_ROWS), (1,)).item())
            rows = min(CHUNK_ROWS, n - r0)
            if b_obj.format == "BF16":
                bw = torch.frombuffer(
                    bytearray(base.payload(b_obj)), dtype=torch.bfloat16
                ).reshape(n, k)
                bx = bw[r0 : r0 + rows].float()
            else:
                b_geom = row_split_geometry(QUANT_FORMATS[b_obj.format], b_obj.shape)
                bx = dequantize_row_split(
                    split_row_planes(base.payload(b_obj), b_geom, r0, rows),
                    QUANT_FORMATS[b_obj.format], (rows, k), dtype=torch.float32,
                )
            d_geom = row_split_geometry(QUANT_FORMATS[d_obj.format], d_obj.shape)
            dx = dequantize_row_split(
                split_row_planes(dst.payload(d_obj), d_geom, r0, rows),
                QUANT_FORMATS[d_obj.format], (rows, k), dtype=torch.float32,
            )
            nan = int(torch.isnan(dx).sum())
            cos = _cosine(bx, dx)
            assert nan == 0, f"{name}: NaN in requantized decode"
            floor = 0.75 if d_obj.format == "Q2G64_F16S" else (
                0.93 if d_obj.format == "Q3G64_F16S" else (
                0.70 if d_obj.format == "Q1G64_F16S" else 0.97))
            assert cos > floor, f"{name}: requant-vs-base cosine {cos:.5f} below {floor}"
            worst = min(worst, cos)
            print(f"  {name} rows[{r0}:{r0 + rows}] {info['src']}->{info['dst']} cos={cos:.5f}")
            del bx, dx
    print(f"OK: verify worst cosine {worst:.5f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=str, help="user recipe file (name=llama_type lines)")
    parser.add_argument("--src", type=str, help="reference .starlight artifact (base of the bake)")
    parser.add_argument("--dst", type=str, help="output .starlight artifact")
    parser.add_argument("--weights-id", type=str, default="NEW groupwise-user-recipe-src@017b9c7a")
    parser.add_argument("--selftest", action="store_true", help="recipe+resolution+roundtrip self-test")
    parser.add_argument("--verify", action="store_true", help="post-bake spot-decode vs the base artifact")
    parser.add_argument("--samples", type=int, default=8, help="tensors to spot-check in --verify")
    args = parser.parse_args(argv)
    if args.selftest:
        assert args.recipe and args.src, "--selftest needs --recipe and --src"
        selftest(args.src, args.recipe)
        return
    if args.verify:
        assert args.src and args.dst, "--verify needs --src and --dst"
        verify(args.src, args.dst, args.samples)
        return
    assert args.recipe and args.src and args.dst, "bake needs --recipe, --src, --dst"
    bake(args.src, args.dst, args.recipe, weights_id=args.weights_id)


if __name__ == "__main__":
    main()
