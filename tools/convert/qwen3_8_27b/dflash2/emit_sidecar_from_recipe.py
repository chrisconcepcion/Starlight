#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen3_8_27b import dflash2_recipe
from tools.convert.qwen3_8_27b.dflash2 import vocab_map as vocab_map_mod
from tools.convert.qwen3_8_27b.dflash2.emit_sidecar import (
    ALIGN, ENCODERS, encode_rowsplit, sha256_file, drift_gate_config,
)

LAYER_MAP = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "attention_conv.base_kernel": "attn_conv_base",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "mlp_conv.base_kernel": "ffn_conv_base",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
}
TOP_MAP = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
}
N_LAYERS = 5
ROWSPLIT = {"w8g32_f16s": ("W8G32_F16S", 8, 32), "q4g64_f16s": ("Q4G64_F16S", 4, 64)}

GEMV_ENCODINGS = {
    "w8g32_f16s": ("W8G32_F16S", 8, 32),
    "q4g64_f16s": ("Q4G64_F16S", 4, 64),
}


def build_name_map() -> dict[str, str]:
    m = {}
    for n in TOP_MAP:
        m[n] = TOP_MAP[n]
    for i in range(N_LAYERS):
        for suffix, out in LAYER_MAP.items():
            m[f"layers.{i}.{suffix}"] = f"blk.{i}.{out}"
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", help="dir containing model.safetensors + config.json (z-lab)")
    ap.add_argument("out_prefix")
    ap.add_argument("--reference-manifest", default="/home/alice/models/dflash2_w8g32.sidecar.json",
                    help="the 09-06 manifest supplying the encoding policy + shape conventions")
    ap.add_argument("--gemv-encoding", default=None, choices=sorted(GEMV_ENCODINGS),
                    help="re-encode every GEMV-class row (the reference manifest's w8g32_f16s rows) "
                         "with this row-split encoding instead of mirroring the reference. "
                         "q4g64_f16s = the speed tier (34 B / 64 weights, ~984 MiB sidecar vs ~1950 MiB "
                         "W8G32; AMD acceptance 3.648 vs 3.620 tok/round — findings, "
                         "). Norm / conv-base rows stay bf16.")
    ap.add_argument("--vocab-map", default=None,
                    help="npy int32 new_to_old (vocab_map.py): remap the selector codebooks' ROWS from the "
                         "ORIGINAL 248320-id space into a pruned artifact's id space. REQUIRED for pruned "
                         "(141312-row) targets: the engine gathers selector_*[id] with the TARGET's ids "
                         "(AMD measurement 2026-10-09: tok/round 2.92 -> 3.62 once remapped)")
    ap.add_argument("--target-tokenizer-sha256", default=None,
                    help="sha256 of the target artifact's frontend/tokenizer.json (recorded in the manifest "
                         "vocab_space block so a loader can prove sidecar and artifact agree)")
    args = ap.parse_args()
    new_to_old = np.load(args.vocab_map) if args.vocab_map else None
    SELECTOR_ROWS = ("selector_predecessor.weight", "selector_successor.weight")

    model_dir = Path(args.model_dir)
    ref = json.load(open(args.reference_manifest))
    ref_rows = {r["name"]: r for r in ref["tensors"]}

    reader = ShardReader.from_file(model_dir / "model.safetensors")
    name_map = build_name_map()

    missing = [s for s in ref_rows if s not in name_map and s not in ("hidden_norm.weight",)]
    extra = [s for s in name_map if name_map[s] not in ref_rows and name_map[s] not in ref_rows]
    for src in name_map:
        if not reader.has(src):
            print(f"FATAL: source tensor missing in z-lab file: {src}", file=sys.stderr)
            return 2

    rows = []
    blobs = bytearray()
    for src_name in sorted(name_map):
        side_name = name_map[src_name]
        ref_row = ref_rows.get(side_name)
        if ref_row is None:
            print(f"skip {src_name} (no reference row for {side_name})", file=sys.stderr)
            continue
        t = reader.get(src_name).to(torch.float32)
        x = t.cpu().numpy().astype(np.float32)
        if new_to_old is not None and side_name in SELECTOR_ROWS:
            x = vocab_map_mod.remap_rows(x.reshape(x.shape[0], -1), new_to_old)
        ne = [int(d) for d in reversed(x.shape)]
        enc = ref_row["encoding"]
        row = {"name": side_name, "gguf_type": "BF16", "ne": ne,
               "elements": int(x.size)}
        if enc in GEMV_ENCODINGS:
            if enc == "w8g32_f16s":
                enc = args.gemv_encoding or enc
            fmt, bits, group = GEMV_ENCODINGS[enc]
            n_dim, k_dim = int(x.shape[0]), int(x.shape[1])
            x2d = x.reshape(n_dim, k_dim)
            payload = encode_rowsplit(x2d, fmt, bits, group)
            row["shape"] = [n_dim, k_dim]
            row["group_size"] = group
        else:
            payload = ENCODERS[enc](x.reshape(-1))
        offset = (len(blobs) + ALIGN - 1) // ALIGN * ALIGN
        blobs.extend(b"\x00" * (offset - len(blobs)))
        blobs.extend(payload)
        row.update({"encoding": enc, "offset": offset, "bytes": len(payload)})
        rows.append(row)

    cfg = json.load(open(model_dir / "config.json"))
    df = cfg.get("dflash_config", {})
    dflash2_config = {
        "architecture": "dflash",
        "block_count": cfg.get("num_hidden_layers"),
        "block_size": df.get("block_size"),
        "conv_kernel_size": df.get("conv_kernel_size"),
        "conv_group_size": df.get("conv_group_size"),
        "selector_rank": df.get("selector_rank"),
        "selector_top_k": df.get("selector_top_k"),
        "mask_token_id": df.get("mask_token_id"),
        "hidden": cfg.get("hidden_size"),
        "ffn": cfg.get("intermediate_size"),
        "heads_q": cfg.get("num_attention_heads"),
        "heads_kv": cfg.get("num_key_value_heads"),
        "head_dim": cfg.get("head_dim"),
        "sliding_window": cfg.get("sliding_window"),
        "rope_freq_base": cfg.get("rope_theta", 10000000),
        "rms_eps": cfg.get("rms_norm_eps"),
        "feature_rows": 5 * cfg.get("hidden_size"),
        "target_layers": [5, 19, 33, 47, 61],
    }
    manifest = {
        "container_rev": 1,
        "source_safetensors": {
            "path": str(model_dir / "model.safetensors"),
            "sha256": sha256_file(str(model_dir / "model.safetensors")),
            "repository": dflash2_recipe.REPOSITORY,
            "revision": dflash2_recipe.REVISION,
        },
        "source_gguf": {
            "path": str(model_dir / "model.safetensors"),
            "sha256": sha256_file(str(model_dir / "model.safetensors")),
        },
        "dflash2_config": dflash2_config,
        "alignment": ALIGN,
        "tensors": rows,
        "vocab_space": (
            {"kind": "pruned", "rows": int(len(new_to_old)),
             "map_sha256": vocab_map_mod.map_sha256(new_to_old),
             "target_tokenizer_sha256": args.target_tokenizer_sha256}
            if new_to_old is not None else
            {"kind": "original", "rows": 248320}),
    }
    with open(args.out_prefix + ".sidecar.json", "w") as f:
        json.dump(manifest, f, indent=1)
    with open(args.out_prefix + ".sidecar.bin", "wb") as f:
        f.write(blobs)
    total = sum(r["bytes"] for r in rows)
    print(f"{len(rows)} tensors, {total:,} B payload -> {args.out_prefix}.sidecar.[json|bin]")
    for enc in sorted({r["encoding"] for r in rows}):
        n = sum(1 for r in rows if r["encoding"] == enc)
        b = sum(r["bytes"] for r in rows if r["encoding"] == enc)
        print(f"  {enc:14s} {n:3d} tensors {b / 2**20:9.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
