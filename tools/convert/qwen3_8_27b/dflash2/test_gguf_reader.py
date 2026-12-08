from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from tools.convert.qwen3_8_27b.dflash2 import gguf_reader as gr

failures = 0


def check(ok: bool, what: str) -> None:
    global failures
    print(f"  {'ok' if ok else 'FAIL'}: {what}")
    if not ok:
        failures += 1


def w_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def w_meta(kv: dict) -> bytes:
    out = struct.pack("<Q", len(kv))
    for key, (vtype, val) in kv.items():
        out += w_str(key) + struct.pack("<I", vtype)
        if vtype in gr._SCALAR_FMT:
            out += struct.pack(gr._SCALAR_FMT[vtype], val)
        elif vtype == gr.META_STRING:
            out += w_str(val)
        elif vtype == gr.META_ARRAY:
            elem_type, elems = val
            out += struct.pack("<I", elem_type) + struct.pack("<Q", len(elems))
            for e in elems:
                if elem_type in gr._SCALAR_FMT:
                    out += struct.pack(gr._SCALAR_FMT[elem_type], e)
                elif elem_type == gr.META_STRING:
                    out += w_str(e)
                else:
                    raise AssertionError("test writer: nested arrays not needed here")
        else:
            raise AssertionError("test writer: unhandled type")
    return out


def w_tensor_info(name: str, dims: list, ggml_type: int, offset: int) -> bytes:
    out = w_str(name) + struct.pack("<I", len(dims))
    out += b"".join(struct.pack("<Q", d) for d in dims)
    out += struct.pack("<I", ggml_type) + struct.pack("<Q", offset)
    return out


def build_gguf(metadata: dict, tensors: list, alignment: int = 32) -> bytes:
    infos = b""
    for name, dims, ggml_type, payload in tensors:
        infos += w_tensor_info(name, dims, ggml_type, 0)
    header_len = 4 + 4 + 8 + len(w_meta(metadata)) + len(infos)
    data_start = (header_len + alignment - 1) // alignment * alignment
    out_infos = b""
    off = 0
    blobs = []
    for name, dims, ggml_type, payload in tensors:
        out_infos += w_tensor_info(name, dims, ggml_type, off)
        blob = payload
        next_off = off + len(blob)
        aligned_end = (next_off + alignment - 1) // alignment * alignment
        blob += b"\x00" * (aligned_end - next_off)
        blobs.append(blob)
        off = aligned_end
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + w_meta(metadata)
    body = header + out_infos
    pad_to = (len(body) + alignment - 1) // alignment * alignment
    return body + b"\x00" * (pad_to - len(body)) + b"".join(blobs)


def main() -> int:
    import tempfile

    print("[Test 1] happy path: every metadata type + tensor types + alignment")
    kv = {
        "general.architecture": (gr.META_STRING, "dflash"),
        "general.alignment": (gr.META_U32, 64),
        "dflash.block_length": (gr.META_U32, 8),
        "dflash.ratio": (gr.META_F32, 0.5),
        "dflash.big": (gr.META_U64, 2**40),
        "dflash.neg": (gr.META_I64, -7),
        "dflash.flag": (gr.META_BOOL, 1),
        "dflash.small": (gr.META_I8, -3),
        "dflash.u16": (gr.META_U16, 65535),
        "dflash.layers": (gr.META_ARRAY, (gr.META_U32, [5, 19, 33, 47, 61])),
        "dflash.names": (gr.META_ARRAY, (gr.META_STRING, ["conv", "selector"])),
        "dflash.dims": (gr.META_ARRAY, (gr.META_F32, [1.0, 2.5, -3.25])),
    }
    q4k_payload = bytes(range(144)) + b"\x11" * 144
    tensors = [
        ("dflash.conv.base", [256, 2], 12, q4k_payload),
        ("dflash.sel.unary", [16], 0, struct.pack("<16f", *range(16))),
        ("dflash.norm.w", [8], 30, struct.pack("<8e", *[0.5] * 8)),
    ]
    blob = build_gguf(kv, tensors, alignment=64)
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(blob)
        p = tf.name

    inv = gr.read_inventory(p)
    check(inv.version == 3, "version 3")
    check(inv.metadata["general.architecture"] == "dflash", "architecture string")
    check(inv.metadata["dflash.layers"] == [5, 19, 33, 47, 61], "u32 array round-trip")
    check(inv.metadata["dflash.names"] == ["conv", "selector"], "string array round-trip")
    check(abs(inv.metadata["dflash.dims"][1] - 2.5) < 1e-6, "f32 array round-trip")
    check(inv.metadata["dflash.big"] == 2**40, "u64 round-trip")
    check(inv.metadata["general.alignment"] == 64 and inv.alignment == 64, "alignment override honored")
    t0 = inv.tensor("dflash.conv.base")
    check(t0 is not None and t0.type_name == "Q4_K" and t0.data_bytes == 288,
          "Q4_K geometry: 512 elems -> 2 blocks x 144 B = 288")
    t1 = inv.tensor("dflash.sel.unary")
    check(t1 is not None and t1.data_bytes == 64 and t1.n_elements == 16, "F32 tensor bytes")
    check(inv.data_start % 64 == 0, "data section 64-aligned")
    check(inv.total_tensor_bytes == 288 + 64 + 16, "total tensor bytes")
    check(inv.summary()["tensor_count"] == 3, "summary tensor count")
    Path(p).unlink()

    print("[Test 2] default alignment (no general.alignment kv) = 32")
    blob32 = build_gguf({"general.architecture": (gr.META_STRING, "dflash")}, tensors, alignment=32)
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(blob32)
        p = tf.name
    inv32 = gr.read_inventory(p)
    check(inv32.alignment == 32 and inv32.data_start % 32 == 0, "default 32-alignment")
    Path(p).unlink()

    print("[Test 3] fail-loud corruption cases")
    cases = {
        "bad magic": b"NOPE" + b"\x00" * 64,
        "bad version": b"GGUF" + struct.pack("<I", 9) + b"\x00" * 64,
        "truncated header": b"GGUF" + struct.pack("<I", 3) + b"\x00" * 4,
    }
    for name, payload in cases.items():
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
            tf.write(payload)
            p = tf.name
        try:
            gr.read_inventory(p)
            check(False, f"{name} raises")
        except gr.GgufError:
            check(True, f"{name} raises GgufError")
        Path(p).unlink()

    blob_bad = build_gguf({}, [("big", [256 * 100], 12, b"\x00" * 144)])
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(blob_bad)
        p = tf.name
    try:
        gr.read_inventory(p)
        check(False, "data-overrun raises")
    except gr.GgufError as e:
        check("exceeds file" in str(e), f"data-overrun raises with offset info: {str(e)[:48]}...")
    Path(p).unlink()

    blob_unknown = build_gguf({}, [("mystery", [64], 55, b"\x00" * 64)])
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(blob_unknown)
        p = tf.name
    try:
        gr.read_inventory(p)
        check(False, "unknown type raises")
    except gr.GgufError as e:
        check("no block geometry" in str(e), "unknown ggml type raises with guidance")
    Path(p).unlink()

    print("[Test 4] Q8_0 + tail-block padding geometry")
    blob_q8 = build_gguf({}, [("q", [40], 8, b"\x00" * (34 * 2))])
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(blob_q8)
        p = tf.name
    inv_q8 = gr.read_inventory(p)
    check(inv_q8.tensor("q").data_bytes == 68, "Q8_0: 40 elems -> ceil(40/32)=2 blocks x 34 B")
    Path(p).unlink()

    print("[Test 5] wide-dim tensors (gemini hardening, credited)")
    blob5 = build_gguf({}, [("t5", [2, 3, 4, 5, 6], 0, b"\x00" * (2 * 3 * 4 * 5 * 6 * 4))])
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(blob5)
        p = tf.name
    inv5 = gr.read_inventory(p)
    check(len(inv5.tensor("t5").dims) == 5 and inv5.tensor("t5").n_elements == 720,
          "5-D tensor parses (n_dims cap 1..8)")
    Path(p).unlink()
    blob8 = build_gguf({}, [("t8", [1, 2, 3, 4, 5, 6, 7, 8], 0, b"\x00" * (40320 * 4))])
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(blob8)
        p = tf.name
    inv8 = gr.read_inventory(p)
    check(len(inv8.tensor("t8").dims) == 8 and inv8.tensor("t8").n_elements == 40320,
          "8-D tensor parses")
    Path(p).unlink()
    blob9 = build_gguf({}, [("t9", [1, 2, 3, 4, 5, 6, 7, 8, 9], 0, b"\x00" * 4)])
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(blob9)
        p = tf.name
    try:
        gr.read_inventory(p)
        check(False, "n_dims=9 rejected")
    except gr.GgufError:
        check(True, "n_dims=9 rejected (cap = corruption guard, not format limit)")
    Path(p).unlink()

    print(f"{'ALL PASS' if failures == 0 else f'FAILURES: {failures}'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
