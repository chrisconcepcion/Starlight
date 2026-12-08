import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

try:
    from gguf import GGUFReader
    from gguf import quants as gq
    from gguf import GGMLQuantizationType as QT
except ImportError:
    GGUFReader = gq = QT = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from tools.convert.qwen3_8_27b.dflash2 import vocab_map as vocab_map_mod
from extract_config import extract as extract_config
from tools.artifact.layouts import encode_row_split, dequantize_row_split

GEMV_GLOBAL = {"fc.weight", "selector_hidden.weight", "selector_predecessor.weight",
               "selector_successor.weight"}
GEMV_BLOCK = {"attn_conv_proj.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
              "attn_output.weight", "ffn_conv_proj.weight", "ffn_gate.weight",
              "ffn_up.weight", "ffn_down.weight"}


def is_gemv(name: str) -> bool:
    if name in GEMV_GLOBAL:
        return True
    parts = name.split(".")
    return len(parts) >= 3 and ".".join(parts[2:]) in GEMV_BLOCK

CONFIG_MANIFEST_FIELDS = [
    "architecture", "block_count", "block_size", "conv_kernel_size",
    "conv_group_size", "selector_rank", "selector_top_k", "mask_token_id",
    "hidden", "ffn", "heads_q", "heads_kv", "head_dim", "sliding_window",
    "rope_freq_base", "rms_eps", "target_layers",
]


def drift_gate_config(constants: dict) -> dict:
    cfg = {k: constants[k] for k in CONFIG_MANIFEST_FIELDS}
    cfg["feature_rows"] = len(constants["target_layers"]) * constants["hidden"]
    return cfg

ALIGN = 256
F16_BYTES = 2


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_f16(x):
    return x.astype(np.float16).tobytes()


def encode_bf16(x):
    f32 = np.asarray(x, dtype=np.float32)
    u = f32.view(np.uint32)
    rnd = ((u >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    u = (u + rnd) >> np.uint32(16)
    return u.astype(np.uint16).tobytes()


def encode_w4g64_f16s(x):
    flat = x.reshape(-1).astype(np.float64)
    pad = (-len(flat)) % 64
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, np.float64)])
    g = flat.reshape(-1, 64)
    scale = np.max(np.abs(g), axis=1) / 8.0
    scale[scale == 0] = 1.0
    codes = np.clip(np.rint(g / scale[:, None]), -8, 7).astype(np.int8) + 8
    lo = codes[:, 0::2]
    hi = codes[:, 1::2]
    packed = (lo | (hi << 4)).astype(np.uint8).tobytes()
    scales = scale.astype(np.float16).tobytes()
    return packed + scales



ENCODERS = {
    "f16": encode_f16,
    "bf16": encode_bf16,
    "w4g64_f16s@0": encode_w4g64_f16s,
}


def quantize_group(x2d: np.ndarray, bits: int, group: int):
    n, k = x2d.shape
    k_pad = (k + 127) // 128 * 128
    gpr = k_pad // group
    x = np.zeros((n, k_pad), np.float64)
    x[:, :k] = x2d
    g = x.reshape(n * gpr, group)
    limit = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(g), axis=1) / limit
    scale[scale == 0] = 1.0
    codes = np.clip(np.rint(g / scale[:, None]), -(2 ** (bits - 1)), limit).astype(np.int8)
    t_codes = torch.from_numpy(codes.reshape(n, gpr, group))
    t_scales = torch.from_numpy(scale.astype(np.float16).reshape(n, gpr))
    return t_codes, t_scales


def encode_rowsplit(x2d: np.ndarray, fmt: str, bits: int, group: int) -> bytes:
    n, k = x2d.shape
    codes, scales = quantize_group(x2d, bits, group)
    return encode_row_split(codes, scales, fmt, (n, k))


def read_inventory_for_config(gguf: str):
    from gguf_reader import read_inventory

    return read_inventory(gguf)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("out_prefix")
    ap.add_argument("--encoding", default="f16",
                    choices=sorted(ENCODERS) + ["w8g32_f16s", "q4g64_f16s"],
                    help="f16 = all rows (study ceiling); w8g32_f16s / q4g64_f16s = "
                         "engine-conformant row-split for GEMV rows (tensor rows stay f16)")
    ap.add_argument("--only", default="")
    ap.add_argument("--set", action="append", default=[],
                    help="name=encoding overrides (mixed-precision ladder)")
    ap.add_argument("--vocab-map", default=None,
                    help="npy int32 new_to_old (vocab_map.py): remap the selector codebooks' ROWS from the ORIGINAL "
                         "248320-id space into a pruned artifact's id space (REQUIRED for a pruned 141312-row target; "
                         "see emit_sidecar_from_recipe.py and)")
    ap.add_argument("--target-tokenizer-sha256", default=None,
                    help="sha256 of the target artifact's frontend/tokenizer.json (manifest vocab_space block)")
    args = ap.parse_args()
    new_to_old = np.load(args.vocab_map) if args.vocab_map else None
    SELECTOR_ROWS = ("selector_predecessor.weight", "selector_successor.weight")
    if new_to_old is not None and not args.target_tokenizer_sha256:
        print("--vocab-map requires --target-tokenizer-sha256 (a pruned sidecar must name the tokenizer it follows)",
              file=sys.stderr)
        return 2

    rowsplit = {"w8g32_f16s": ("W8G32_F16S", 8, 32), "q4g64_f16s": ("Q4G64_F16S", 4, 64)}
    only = {n for n in args.only.split(",") if n}
    overrides = dict(kv.split("=", 1) for kv in args.set)
    for name, enc in overrides.items():
        if enc not in ENCODERS and enc not in rowsplit:
            print(f"unknown encoding for {name}: {enc}", file=sys.stderr)
            return 2
    if GGUFReader is None:
        print("emit_sidecar.py GGUF route needs gguf-py (pip install gguf); the official-BF16 "
              "route is emit_sidecar_from_recipe.py", file=sys.stderr)
        return 2
    cfg_constants = extract_config(read_inventory_for_config(args.gguf))
    reader = GGUFReader(args.gguf)
    rows = []
    blobs = bytearray()
    for t in reader.tensors:
        if only and t.name not in only:
            continue
        data = np.asarray(t.data)
        if t.tensor_type in (QT.F32, QT.F16, QT.BF16):
            xf = data.astype(np.float32)
        else:
            xf = gq.dequantize(data, t.tensor_type).astype(np.float32)
        enc = overrides.get(t.name, args.encoding)
        if not is_gemv(t.name) and enc == "f16" and t.name not in overrides:
            enc = "bf16"
        if enc in rowsplit and t.name not in overrides and not is_gemv(t.name):
            enc = "bf16"
        ne = [int(d) for d in t.shape]
        n_elements = int(t.n_elements)
        if new_to_old is not None and t.name in SELECTOR_ROWS:
            xf = vocab_map_mod.remap_rows(xf.reshape(ne[1], ne[0]), new_to_old)
            ne = [ne[0], int(xf.shape[0])]
            n_elements = int(xf.size)
        row = {"name": t.name, "gguf_type": t.tensor_type.name, "ne": ne,
               "elements": n_elements}
        if enc in rowsplit:
            if not is_gemv(t.name):
                print(f"row-split encoding {enc} requested on non-GEMV row {t.name}",
                      file=sys.stderr)
                return 2
            fmt, bits, group = rowsplit[enc]
            k, n = ne[0], ne[1]
            x2d = xf.reshape(-1)
            if x2d.size != n * k:
                print(f"{t.name}: elements != N*K", file=sys.stderr)
                return 2
            x2d = x2d.reshape(n, k)
            payload = encode_rowsplit(x2d, fmt, bits, group)
            row["shape"] = [n, k]
            row["group_size"] = group
        else:
            payload = ENCODERS[enc](xf.reshape(-1))
        offset = (len(blobs) + ALIGN - 1) // ALIGN * ALIGN
        blobs.extend(b"\x00" * (offset - len(blobs)))
        blobs.extend(payload)
        row.update({"encoding": enc, "offset": offset, "bytes": len(payload)})
        rows.append(row)

    manifest = {
        "container_rev": 1,
        "source_gguf": {
            "path": args.gguf,
            "sha256": sha256_file(args.gguf),
        },
        "dflash2_config": drift_gate_config(cfg_constants),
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
