#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from tools.artifact.layouts import dequantize_row_split, encode_row_split

ALIGN = 256
DEFAULT_BASE = "/home/alice/models/dflash2/qwen38_27b_dflash2_zlab_q4g64_pruned.sidecar.json"
DEFAULT_SRC = "/home/alice/models/dflash2/hf_syvai_w4a16"
DEFAULT_BF16 = "/home/alice/models/dflash2/hf_zlab_bf16"
GROUP = 64
SRC_GROUP = 128

_LAYER = {
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
}


def syvai_module(sidecar_name: str):
    if sidecar_name == "fc.weight":
        return "fc"
    m = re.fullmatch(r"blk\.(\d+)\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight", sidecar_name)
    if m:
        return f"layers.{m.group(1)}.{_LAYER[m.group(2)]}"
    return None


def unpack_int4(packed: torch.Tensor, n: int, k: int) -> torch.Tensor:
    assert packed.dtype == torch.int32 and packed.shape == (n, k // 8), (packed.dtype, packed.shape, (n, k))
    out = torch.empty((n, k), dtype=torch.int8)
    for j in range(8):
        out[:, j::8] = (((packed >> (4 * j)) & 0xF) - 8).to(torch.int8)
    return out


def pack_int4(codes: torch.Tensor) -> torch.Tensor:
    n, k = codes.shape
    u = (codes.to(torch.int32) + 8) & 0xF
    out = torch.zeros((n, k // 8), dtype=torch.int32)
    for j in range(8):
        out |= u[:, j::8] << (4 * j)
    return out


def to_q4g64_rows(codes: torch.Tensor, scale128: torch.Tensor):
    n, k = codes.shape
    assert k % SRC_GROUP == 0
    assert int(codes.min()) >= -8 and int(codes.max()) <= 7, (int(codes.min()), int(codes.max()))
    assert scale128.dtype == torch.float16 and scale128.shape == (n, k // SRC_GROUP), (scale128.dtype, scale128.shape)
    s64 = scale128.repeat_interleave(SRC_GROUP // GROUP, dim=1).contiguous()
    return codes.reshape(n, k // GROUP, GROUP), s64


def dequant_w4a16(codes: torch.Tensor, scale128: torch.Tensor) -> torch.Tensor:
    n, k = codes.shape
    return (codes.reshape(n, k // SRC_GROUP, SRC_GROUP).to(torch.float32) * scale128.to(torch.float32)[:, :, None]).reshape(n, k)


class SafetensorsFile:
    def __init__(self, path):
        self.f = open(path, "rb")
        n = struct.unpack("<Q", self.f.read(8))[0]
        self.h = json.loads(self.f.read(n))
        self.h.pop("__metadata__", None)
        self.base = 8 + n

    def get(self, name):
        e = self.h[name]
        lo, hi = e["data_offsets"]
        self.f.seek(self.base + lo)
        raw = bytearray(self.f.read(hi - lo))
        dt = {"I32": torch.int32, "I64": torch.int64, "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}[e["dtype"]]
        return torch.frombuffer(raw, dtype=dt).reshape(e["shape"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_prefix", nargs="?")
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--bf16", default=DEFAULT_BF16)
    ap.add_argument("--verify", action="store_true", help="decode every emitted row through the engine's row-split dequant and compare with the checkpoint dequant (bit-exact)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.out_prefix:
        ap.error("need OUT_PREFIX")

    base_man = json.load(open(a.base))
    base_blob = np.memmap(Path(a.base).with_suffix(".bin"), dtype=np.uint8, mode="r")
    st = SafetensorsFile(Path(a.src) / "model.safetensors")
    bf16 = None
    try:
        from tools.convert.common.safetensors import ShardReader
        from tools.convert.qwen3_8_27b.dflash2.emit_sidecar_from_recipe import build_name_map
        bf16 = ShardReader.from_file(Path(a.bf16) / "model.safetensors")
        src_of = {v: k for k, v in build_name_map().items()}
    except Exception as e:
        print(f"(no bf16 comparison: {e})")

    out_rows, blob, report = [], bytearray(), {}
    for r in base_man["tensors"]:
        name = r["name"]
        mod = syvai_module(name)
        row = dict(r)
        if mod is not None:
            assert r["encoding"] == "q4g64_f16s", (name, r["encoding"])
            n, k = (int(v) for v in st.get(f"{mod}.weight_shape").tolist())
            assert r["shape"] == [n, k], (name, r["shape"], (n, k))
            codes = unpack_int4(st.get(f"{mod}.weight_packed"), n, k)
            sc = st.get(f"{mod}.weight_scale")
            c64, s64 = to_q4g64_rows(codes, sc)
            payload = encode_row_split(c64, s64, "Q4G64_F16S", (n, k))
            row.update({"encoding": "q4g64_f16s", "bytes": len(payload)})
            deq = dequant_w4a16(codes, sc)
            entry = {"shape": [n, k], "scale_min": float(sc.float().min()), "scale_max": float(sc.float().max())}
            if a.verify:
                back = dequantize_row_split(torch.frombuffer(bytearray(payload), dtype=torch.uint8), "Q4G64_F16S", (n, k), dtype=torch.float32)
                assert torch.equal(back.to(torch.float32).reshape(n, k), deq), f"{name}: container dequant != checkpoint dequant"
                entry["container_dequant_bit_exact"] = True
            if bf16 is not None:
                x = bf16.get(src_of[name]).to(torch.float32)
                entry["relrms_vs_bf16_gptq"] = float(torch.linalg.vector_norm(deq - x) / torch.linalg.vector_norm(x))
                base_payload = torch.frombuffer(bytearray(bytes(base_blob[r["offset"]: r["offset"] + r["bytes"]])), dtype=torch.uint8)
                inc = dequantize_row_split(base_payload, "Q4G64_F16S", (n, k), dtype=torch.float32).to(torch.float32).reshape(n, k)
                entry["relrms_vs_bf16_incumbent_rtn"] = float(torch.linalg.vector_norm(inc - x) / torch.linalg.vector_norm(x))
            report[name] = entry
            print(f"  import {name:26s} [{n:5d},{k:5d}] scales [{entry['scale_min']:.5f},{entry['scale_max']:.5f}]"
                  + (f" relRMS vs bf16: GPTQ {entry['relrms_vs_bf16_gptq']:.4f}  incumbent-RTN {entry['relrms_vs_bf16_incumbent_rtn']:.4f}" if bf16 is not None else ""), flush=True)
        else:
            payload = bytes(base_blob[r["offset"]: r["offset"] + r["bytes"]])
        off = (len(blob) + ALIGN - 1) // ALIGN * ALIGN
        blob.extend(b"\x00" * (off - len(blob)))
        blob.extend(payload)
        row["offset"] = off
        row["bytes"] = len(payload)
        out_rows.append(row)

    man = dict(base_man)
    man["tensors"] = out_rows
    man["provenance_w4a16_import"] = {
        "purpose": "A/B of the GPTQ W4A16 drafter (syvai/Qwen3.8-27B-DFlash2-W4A16) inside the incumbent Q4G64 container: values only, same kernel/bytes/VRAM",
        "servable": True,
        "source_repo": "syvai/Qwen3.8-27B-DFlash2-W4A16", "source_revision": "4d30ec736ffc6b8688dc2ae2b502d9b48bdec279",
        "source_model_safetensors_lfs_sha256_prefix": "ec26996e6a0745ab",
        "format": "compressed-tensors pack-quantized, group 128, symmetric, int4 (nibble = q + 8)",
        "mapping": "signed_code = nibble - 8; q4g64 scale pair = the group-128 f16 scale repeated twice (exact; --verify proves bit equality of the dequantized rows)",
        "rows_imported": sorted(report), "per_row": report,
        "base": a.base,
        "untouched_rows": "byte-identical to base (conv projections, selector tables, norms)",
    }
    Path(a.out_prefix + ".sidecar.json").write_text(json.dumps(man, indent=1))
    Path(a.out_prefix + ".sidecar.bin").write_bytes(bytes(blob))
    tot = sum(rr["bytes"] for rr in out_rows)
    print(f"{len(out_rows)} tensors, {tot:,} B payload, {len(report)} rows imported -> {a.out_prefix}.sidecar.[json|bin]")
    if bf16 is not None and report:
        g = [e["relrms_vs_bf16_gptq"] for e in report.values()]
        i = [e["relrms_vs_bf16_incumbent_rtn"] for e in report.values()]
        print(f"  mean weight relRMS vs bf16 over imported rows: GPTQ W4A16 {sum(g) / len(g):.4f}   incumbent absmax-RTN Q4G64 {sum(i) / len(i):.4f}")
    return 0


def selftest():
    torch.manual_seed(11)
    c = torch.randint(-8, 8, (6, 256), dtype=torch.int8)
    p = pack_int4(c)
    assert torch.equal(unpack_int4(p, 6, 256), c)
    w = torch.tensor([[0x76543210]], dtype=torch.int32)
    assert unpack_int4(w, 1, 8).tolist() == [[-8, -7, -6, -5, -4, -3, -2, -1]]
    n, k = 64, 512
    codes = torch.randint(-8, 8, (n, k), dtype=torch.int8)
    sc = (torch.rand(n, k // 128) * 0.02 + 0.001).to(torch.float16)
    c64, s64 = to_q4g64_rows(codes, sc)
    payload = encode_row_split(c64, s64, "Q4G64_F16S", (n, k))
    back = dequantize_row_split(torch.frombuffer(bytearray(payload), dtype=torch.uint8), "Q4G64_F16S", (n, k), dtype=torch.float32)
    assert torch.equal(back.to(torch.float32).reshape(n, k), dequant_w4a16(codes, sc)), "container dequant != W4A16 dequant"
    assert torch.equal(s64[:, 0], s64[:, 1]) and torch.equal(s64[:, 2], s64[:, 3]) and not torch.equal(s64[:, 1], s64[:, 2])
    try:
        to_q4g64_rows(codes.clone().index_fill_(1, torch.tensor([0]), 9), sc)
        raise SystemExit("selftest FAIL: out-of-range code accepted")
    except AssertionError:
        pass
    try:
        to_q4g64_rows(codes, sc.to(torch.bfloat16))
        raise SystemExit("selftest FAIL: bf16 scale accepted")
    except AssertionError:
        pass
    assert syvai_module("fc.weight") == "fc"
    assert syvai_module("blk.4.ffn_down.weight") == "layers.4.mlp.down_proj"
    assert syvai_module("blk.0.attn_output.weight") == "layers.0.self_attn.o_proj"
    assert syvai_module("blk.0.attn_conv_proj.weight") is None and syvai_module("selector_hidden.weight") is None
    print("emit_w4a16_import selftest: PASS (nibble layout, container roundtrip exact, scale repeat, refusals, name map)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
