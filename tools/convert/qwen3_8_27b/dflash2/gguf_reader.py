from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
SUPPORTED_VERSIONS = (2, 3)


class GgufError(ValueError):
    pass


META_U8, META_I8, META_U16, META_I16, META_U32, META_I32 = 0, 1, 2, 3, 4, 5
META_F32, META_BOOL, META_STRING, META_ARRAY, META_U64, META_I64, META_F64 = 6, 7, 8, 9, 10, 11, 12

_SCALAR_FMT = {
    META_U8: "<B", META_I8: "<b", META_U16: "<H", META_I16: "<h",
    META_U32: "<I", META_I32: "<i", META_F32: "<f", META_BOOL: "<B",
    META_U64: "<Q", META_I64: "<q", META_F64: "<d",
}


class _Cursor:
    __slots__ = ("buf", "pos", "limit")

    def __init__(self, buf, limit):
        self.buf = buf
        self.pos = 0
        self.limit = limit

    def take(self, n: int, what: str):
        if self.pos + n > self.limit:
            raise GgufError(f"truncated at offset {self.pos}: need {n} bytes for {what}")
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self, what: str) -> int:
        return struct.unpack("<I", self.take(4, what))[0]

    def u64(self, what: str) -> int:
        return struct.unpack("<Q", self.take(8, what))[0]

    def string(self, what: str) -> str:
        n = self.u64(f"{what} length")
        if n > 64 * 1024 * 1024:
            raise GgufError(f"implausible {what} length {n} at offset {self.pos}")
        return self.take(n, what).decode("utf-8", errors="replace")


def _read_meta_value(cur: _Cursor, vtype: int, depth: int):
    if vtype in _SCALAR_FMT:
        return struct.unpack(_SCALAR_FMT[vtype], cur.take(struct.calcsize(_SCALAR_FMT[vtype]), "meta scalar"))[0]
    if vtype == META_STRING:
        return cur.string("meta string")
    if vtype == META_ARRAY:
        if depth > 4:
            raise GgufError(f"meta array nesting > 4 at offset {cur.pos}")
        elem_type = cur.u32("meta array elem type")
        count = cur.u64("meta array count")
        if count > 16 * 1024 * 1024:
            raise GgufError(f"implausible meta array count {count} at offset {cur.pos}")
        return [_read_meta_value(cur, elem_type, depth + 1) for _ in range(count)]
    raise GgufError(f"unknown metadata value type {vtype} at offset {cur.pos}")


GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    30: ("BF16", 1, 2),
}


@dataclass
class TensorInfo:
    name: str
    dims: list
    ggml_type: int
    offset: int
    data_bytes: int

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.ggml_type, (f"UNKNOWN({self.ggml_type})", None, None))[0]

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


@dataclass
class GgufInventory:
    version: int
    metadata: dict = field(default_factory=dict)
    tensors: list = field(default_factory=list)
    data_start: int = 0
    file_size: int = 0
    alignment: int = DEFAULT_ALIGNMENT

    def tensor(self, name: str) -> TensorInfo | None:
        for t in self.tensors:
            if t.name == name:
                return t
        return None

    @property
    def total_tensor_bytes(self) -> int:
        return sum(t.data_bytes for t in self.tensors)

    def summary(self) -> dict:
        by_type: dict = {}
        for t in self.tensors:
            e = by_type.setdefault(t.type_name, {"count": 0, "bytes": 0})
            e["count"] += 1
            e["bytes"] += t.data_bytes
        return {
            "version": self.version,
            "alignment": self.alignment,
            "metadata_keys": sorted(self.metadata.keys()),
            "tensor_count": len(self.tensors),
            "total_tensor_bytes": self.total_tensor_bytes,
            "by_type": by_type,
            "architecture": self.metadata.get("general.architecture"),
            "file_size": self.file_size,
        }


def _tensor_data_bytes(t: TensorInfo) -> int:
    spec = GGML_TYPES.get(t.ggml_type)
    if spec is None:
        raise GgufError(
            f"tensor {t.name!r}: ggml type {t.ggml_type} has no block geometry in the "
            "reader table — extend GGML_TYPES before trusting an inventory of this artifact"
        )
    _, block_size, bytes_per_block = spec
    n = t.n_elements
    blocks, rem = divmod(n, block_size)
    if rem:
        blocks += 1
    return blocks * bytes_per_block


def read_inventory(path: str | Path) -> GgufInventory:
    path = Path(path)
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    try:
        cur = _Cursor(buf, file_size)
        if cur.take(4, "magic") != MAGIC:
            raise GgufError("bad magic: not a GGUF file")
        version = cur.u32("version")
        if version not in SUPPORTED_VERSIONS:
            raise GgufError(f"unsupported GGUF version {version} (supported: {SUPPORTED_VERSIONS})")
        tensor_count = cur.u64("tensor count")
        kv_count = cur.u64("metadata kv count")

        metadata: dict = {}
        for _ in range(kv_count):
            key = cur.string("metadata key")
            vtype = cur.u32("metadata value type")
            metadata[key] = _read_meta_value(cur, vtype, 0)

        tensors: list = []
        for _ in range(tensor_count):
            name = cur.string("tensor name")
            n_dims = cur.u32("tensor n_dims")
            if not 1 <= n_dims <= 8:
                raise GgufError(f"tensor {name!r}: implausible n_dims {n_dims} at offset {cur.pos}")
            dims = [cur.u64(f"tensor {name!r} dim") for _ in range(n_dims)]
            ggml_type = cur.u32("tensor ggml type")
            offset = cur.u64("tensor offset")
            t = TensorInfo(name=name, dims=dims, ggml_type=ggml_type, offset=offset, data_bytes=0)
            t.data_bytes = _tensor_data_bytes(t)
            tensors.append(t)

        alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
        if not isinstance(alignment, int) or alignment <= 0 or alignment & (alignment - 1):
            raise GgufError(f"general.alignment must be a positive power of two, got {alignment!r}")

        data_start = (cur.pos + alignment - 1) // alignment * alignment
        inv = GgufInventory(version=version, metadata=metadata, tensors=tensors,
                            data_start=data_start, file_size=file_size, alignment=alignment)

        for t in tensors:
            end = t.offset + t.data_bytes
            if data_start + end > file_size:
                raise GgufError(
                    f"tensor {t.name!r} data [{t.offset}..{end}) exceeds file "
                    f"({file_size} B, data_start {data_start}) — truncated or misaligned artifact"
                )
        return inv
    finally:
        buf.close()


def main(argv: list[str]) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="GGUF inventory reader (DFlash2 Slice 1)")
    ap.add_argument("gguf", help="path to a GGUF file")
    ap.add_argument("--tensors", action="store_true", help="list every tensor")
    args = ap.parse_args(argv)
    inv = read_inventory(args.gguf)
    out = inv.summary()
    if args.tensors:
        out["tensors"] = [
            {"name": t.name, "dims": t.dims, "type": t.type_name,
             "elements": t.n_elements, "bytes": t.data_bytes}
            for t in inv.tensors
        ]
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv[1:]))
