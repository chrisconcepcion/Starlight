from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from tools.convert.qwen3_8_27b.dflash2.gguf_reader import read_inventory

PER_BLOCK = [
    "attn_conv_base", "attn_conv_proj.weight", "attn_k.weight", "attn_k_norm.weight",
    "attn_norm.weight", "attn_output.weight", "attn_q.weight", "attn_q_norm.weight",
    "attn_v.weight", "ffn_conv_base", "ffn_conv_proj.weight", "ffn_down.weight",
    "ffn_gate.weight", "ffn_norm.weight", "ffn_up.weight",
]
GLOBAL = ["enc.output_norm.weight", "fc.weight", "output_norm.weight",
          "selector_hidden.weight", "selector_predecessor.weight", "selector_successor.weight"]

REQUIRED_META = [
    "dflash.block_count", "dflash.block_size", "dflash.conv_kernel_size",
    "dflash.conv_group_size", "dflash.selector_rank", "dflash.selector_top_k",
    "dflash.target_layers", "dflash.attention.head_count",
    "dflash.attention.head_count_kv", "dflash.attention.key_length",
    "dflash.attention.value_length", "dflash.attention.sliding_window",
    "dflash.attention.layer_norm_rms_epsilon",
    "dflash.attention.causal", "dflash.embedding_length",
    "dflash.feed_forward_length", "dflash.rope.dimension_sections",
    "tokenizer.ggml.mask_token_id", "general.architecture",
]


def extract(inv) -> dict:
    m = inv.metadata
    missing = [k for k in REQUIRED_META if k not in m]
    if missing:
        raise ValueError(f"artifact metadata missing required keys: {missing}")
    if m["general.architecture"] != "dflash":
        raise ValueError(f"architecture {m['general.architecture']!r} != 'dflash'")

    block_count = int(m["dflash.block_count"])
    block_size = int(m["dflash.block_size"])
    conv_kernel = int(m["dflash.conv_kernel_size"])
    conv_group = int(m["dflash.conv_group_size"])
    selector_rank = int(m["dflash.selector_rank"])
    selector_top_k = int(m["dflash.selector_top_k"])
    target_layers = [int(v) for v in m["dflash.target_layers"]]
    mask_token_id = int(m["tokenizer.ggml.mask_token_id"])
    hidden = int(m["dflash.embedding_length"])
    rope_sections = [int(v) for v in m["dflash.rope.dimension_sections"]]
    head_dim = int(m["dflash.attention.key_length"])
    rope_rotary_dim = 2 * sum(rope_sections)
    if rope_rotary_dim <= 0 or rope_rotary_dim % 2:
        raise ValueError(f"rope sections {rope_sections} -> unusable rotary width "
                         f"{rope_rotary_dim}")
    if rope_rotary_dim > head_dim:
        raise ValueError(f"rope sections {rope_sections} -> rotary width "
                         f"{rope_rotary_dim} exceeds head_dim {head_dim}")

    names = [t.name for t in inv.tensors]
    expected = set(GLOBAL)
    for blk in range(block_count):
        for suffix in PER_BLOCK:
            prefix = f"blk.{blk}."
            if suffix.endswith(".weight"):
                expected.add(prefix + suffix)
            else:
                expected.add(prefix + suffix)
    unexpected = [n for n in names if n not in expected and not n.startswith("blk.")]
    block_names = [n for n in names if n.startswith("blk.")]
    missing_tensors = sorted(e for e in expected if e not in set(block_names) | set(GLOBAL)
                             and "." not in e.replace("blk.", "", 1).split(".")[0:1])
    expected_block_names = set()
    for blk in range(block_count):
        for suffix in PER_BLOCK:
            expected_block_names.add(f"blk.{blk}.{suffix}")
    actual_block_names = set(block_names)
    missing_tensors = sorted(expected_block_names - actual_block_names)
    extra_tensors = sorted(actual_block_names - expected_block_names)
    if missing_tensors:
        raise ValueError(f"artifact missing expected block tensors: {missing_tensors[:6]}")
    if extra_tensors:
        raise ValueError(f"unexpected block tensors: {extra_tensors[:6]}")

    fc = inv.tensor("fc.weight")
    taps_x_hidden = fc.dims[0]
    if taps_x_hidden != len(target_layers) * hidden:
        raise ValueError(
            f"fc.weight input {taps_x_hidden} != target_layers({len(target_layers)}) "
            f"x hidden({hidden}) — tap count and fusion layer disagree")
    for t in ("selector_predecessor.weight", "selector_successor.weight"):
        tt = inv.tensor(t)
        if tt.dims[0] != selector_rank:
            raise ValueError(f"{t}: codebook rows {tt.dims} inconsistent with rank {selector_rank}")
        if tt.dims[1] < 1:
            raise ValueError(f"{t}: empty codebook")
    sh = inv.tensor("selector_hidden.weight")
    if sh.dims[1] != selector_rank or sh.dims[0] != hidden:
        raise ValueError(f"selector_hidden {sh.dims} != [hidden, rank]")
    conv_base = inv.tensor("blk.0.attn_conv_base")
    if conv_base.dims[1] != conv_kernel or conv_base.dims[2] != 2:
        raise ValueError(f"attn_conv_base {conv_base.dims} != [C, {conv_kernel}, 2]")
    conv_proj = inv.tensor("blk.0.attn_conv_proj.weight")
    if conv_proj.dims[0] != hidden and conv_proj.dims[0] != len(target_layers) * hidden:
        raise ValueError(f"attn_conv_proj {conv_proj.dims} unexpected")

    return {
        "architecture": m["general.architecture"],
        "model_name": m.get("general.name"),
        "block_count": block_count,
        "block_size": block_size,
        "conv_kernel_size": conv_kernel,
        "conv_group_size": conv_group,
        "selector_rank": selector_rank,
        "selector_top_k": selector_top_k,
        "target_layers": target_layers,
        "mask_token_id": mask_token_id,
        "hidden": hidden,
        "ffn": int(m["dflash.feed_forward_length"]),
        "heads_q": int(m["dflash.attention.head_count"]),
        "heads_kv": int(m["dflash.attention.head_count_kv"]),
        "head_dim": head_dim,
        "sliding_window": int(m["dflash.attention.sliding_window"]),
        "causal": bool(m["dflash.attention.causal"]),
        "rope_dimension_sections": rope_sections,
        "rope_rotary_dim": rope_rotary_dim,
        "rope_freq_base": float(m["dflash.rope.freq_base"]),
        "rms_eps": float(m["dflash.attention.layer_norm_rms_epsilon"]),
        "context_length": int(m["dflash.context_length"]),
        "quantization": {t.type_name: 1 for t in inv.tensors},
        "total_tensor_bytes": inv.total_tensor_bytes,
    }


def emit_header(constants: dict) -> str:
    tl = ", ".join(str(v) for v in constants["target_layers"])
    rs = ", ".join(str(v) for v in constants["rope_dimension_sections"])
    rot = constants["rope_rotary_dim"]
    tail = ("FULL-HEAD rope, no untouched tail" if rot == constants["head_dim"]
            else f"PARTIAL rotary - dims >= {rot} stay unrotated")
    return f"""
// GENERATED by tools/convert/qwen3_8_27b/dflash2/extract_config.py from the
// DFlash2 artifact metadata — do not hand-edit; regenerate instead.
// Source: general.name = {constants['model_name']!r}
static constexpr int block_count      = {constants['block_count']};
static constexpr int block_size       = {constants['block_size']};
static constexpr int conv_kernel_size = {constants['conv_kernel_size']};
static constexpr int conv_group_size  = {constants['conv_group_size']};
static constexpr int selector_rank    = {constants['selector_rank']};
static constexpr int selector_top_k   = {constants['selector_top_k']};
static constexpr int mask_token_id    = {constants['mask_token_id']};
static constexpr int hidden           = {constants['hidden']};
static constexpr int ffn              = {constants['ffn']};
static constexpr int heads_q          = {constants['heads_q']};
static constexpr int heads_kv         = {constants['heads_kv']};
static constexpr int head_dim         = {constants['head_dim']};
static constexpr int sliding_window   = {constants['sliding_window']};
static constexpr std::array<int, {len(constants['target_layers'])}> target_feature_layers{{{tl}}};
static constexpr float rope_freq_base = {constants['rope_freq_base']!r}f;
static constexpr float rms_eps        = {constants['rms_eps']!r}f;
// rope dimension sections: {{{rs}}} — the entries count PAIRS per axis, so the
// rotary WIDTH the engine must pass to ops::rope is 2*sum(sections) = {rot}
// ([I5]). Against head_dim {constants['head_dim']}: {tail}.
static constexpr int rope_rotary_dim  = {rot};
"""


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="DFlash2 config extractor")
    ap.add_argument("gguf")
    ap.add_argument("--emit-header", default=None, help="write the C++ snippet to PATH")
    args = ap.parse_args(argv)
    inv = read_inventory(args.gguf)
    constants = extract(inv)
    text = json.dumps(constants, indent=2, sort_keys=True)
    if args.emit_header:
        Path(args.emit_header).write_text(emit_header(constants))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
