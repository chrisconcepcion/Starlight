#!/usr/bin/env python3

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import math
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

MAGIC = b"STARLT\x00\x02"
LEGACY_MAGIC = bytes.fromhex("4e494e4645520002")
PREFIX = struct.Struct("<8sQ")
PAYLOAD_ALIGNMENT = 4096
OBJ_ALIGN = 256

SOURCE_REPO = "Qwen/Qwen3.8-27B"
SOURCE_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"

E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_TIE_UP = (0.75, 1.75, 3.5)

FUSED_PARTS = {
    "gdn/query_key_value_z": ("gdn/query_key", "gdn/value_z"),
    "attention/query_key_gate_value": ("attention/query_key", "attention/gate_value"),
}
TEXT_CLASSES = (
    "mlp/down",
    "gdn/query_key_value_z",
    "gdn/output",
    "attention/query_key_gate_value",
    "attention/output",
)


def native_recipe_names(name: str) -> list[str]:
    if name.startswith("mtp/"):
        return [name]
    for suffix, parts in FUSED_PARTS.items():
        if name.endswith(suffix):
            return [name[: -len(suffix)] + p for p in parts]
    return [name]


class RemoteSafetensors:

    def __init__(self, repo: str = SOURCE_REPO, revision: str = SOURCE_REVISION, retries: int = 6):
        self.repo, self.revision, self.retries = repo, revision, retries
        self._headers: dict[str, tuple[int, dict]] = {}
        self._urls: dict[str, str] = {}
        self.bytes_fetched = 0
        self._lock = threading.Lock()
        self._cache: "collections.OrderedDict[str, torch.Tensor]" = collections.OrderedDict()
        index = json.loads(self._get_bytes("model.safetensors.index.json"))
        self.weight_map: dict[str, str] = dict(index["weight_map"])

    def _url(self, rel: str) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{rel}"

    def _open(self, rel: str, start: int | None = None, end: int | None = None):
        url = self._urls.get(rel) or self._url(rel)
        req = urllib.request.Request(url)
        if start is not None:
            req.add_header("Range", f"bytes={start}-{end}")
        return urllib.request.urlopen(req, timeout=120)

    def _get_bytes(self, rel: str, start: int | None = None, end: int | None = None) -> bytes:
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                with self._open(rel, start, end) as resp:
                    data = resp.read()
                    final = resp.geturl()
                if start is not None and len(data) != end - start + 1:
                    raise IOError(f"short read {len(data)} != {end - start + 1}")
                if final != self._url(rel):
                    self._urls[rel] = final
                self.bytes_fetched += len(data)
                return data
            except (urllib.error.URLError, IOError, OSError) as exc:
                last = exc
                self._urls.pop(rel, None)
                time.sleep(min(30.0, 1.5 * 2 ** attempt))
        raise RuntimeError(f"fetch failed {rel} [{start}:{end}]: {last}")

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def _header(self, shard: str) -> tuple[int, dict]:
        if shard not in self._headers:
            n = struct.unpack("<Q", self._get_bytes(shard, 0, 7))[0]
            hdr = json.loads(self._get_bytes(shard, 8, 8 + n - 1))
            self._headers[shard] = (8 + n, hdr)
        return self._headers[shard]

    def get(self, name: str) -> torch.Tensor:
        with self._lock:
            hit = self._cache.get(name)
            if hit is not None:
                self._cache.move_to_end(name)
                return hit
        shard = self.weight_map[name]
        base, hdr = self._header(shard)
        ent = hdr[name]
        lo, hi = ent["data_offsets"]
        raw = bytearray(self._get_bytes(shard, base + lo, base + hi - 1))
        dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[ent["dtype"]]
        t = torch.frombuffer(raw, dtype=dt).reshape(ent["shape"])
        with self._lock:
            self._cache[name] = t
            while len(self._cache) > 10:
                self._cache.popitem(last=False)
        return t

    def get_rows(self, name: str, row_ids, workers: int = 8) -> torch.Tensor:
        shard = self.weight_map[name]
        base, hdr = self._header(shard)
        ent = hdr[name]
        assert ent["dtype"] == "BF16" and len(ent["shape"]) == 2, (name, ent["dtype"], ent["shape"])
        C = ent["shape"][1]
        lo = ent["data_offsets"][0]
        rb = C * 2

        def one(r: int) -> torch.Tensor:
            a = base + lo + r * rb
            return torch.frombuffer(bytearray(self._get_bytes(shard, a, a + rb - 1)), dtype=torch.bfloat16)

        with cf.ThreadPoolExecutor(workers) as ex:
            rows = list(ex.map(one, [int(r) for r in row_ids]))
        return torch.stack(rows)


class LocalSafetensors:
    def __init__(self, model_dir: str):
        from safetensors import safe_open

        self.dir = Path(model_dir)
        index = json.loads((self.dir / "model.safetensors.index.json").read_text())
        self.weight_map = dict(index["weight_map"])
        self._open_shard = None
        self._handle = None

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get_rows(self, name: str, row_ids, workers: int = 1) -> torch.Tensor:
        return self.get(name)[torch.as_tensor([int(r) for r in row_ids])]

    def get(self, name: str) -> torch.Tensor:
        from safetensors import safe_open

        shard = self.weight_map[name]
        if self._open_shard != shard:
            self._handle = safe_open(str(self.dir / shard), framework="pt", device="cpu")
            self._open_shard = shard
        return self._handle.get_tensor(name)


def materialize_bf16(name: str, reader, native=None) -> torch.Tensor:
    from tools.convert.qwen3_6_27b import recipe as native_recipe

    native = native or native_recipe
    parts = []
    for rn in native_recipe_names(name):
        rec = native.RECIPES_BY_NAME[rn]
        parts.append(native.materialize_recipe(rec, reader, None))
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def e2m1_encode_mag(x: torch.Tensor) -> torch.Tensor:
    mids = torch.tensor(_MIDS, dtype=torch.float32)
    code = torch.bucketize(x, mids, right=False)
    tie_up = torch.zeros_like(x, dtype=torch.bool)
    for t in _TIE_UP:
        tie_up |= x == t
    return code + tie_up.to(code.dtype)


def _lattice(dtype=torch.float32) -> torch.Tensor:
    return torch.tensor(E2M1_MAG, dtype=dtype)


def ceil_log2_k(amax: torch.Tensor) -> torch.Tensor:
    x = amax / 6.0
    mant, ex = torch.frexp(x)
    k = ex - (mant == 0.5).to(ex.dtype)
    return torch.where(amax > 0, k, torch.zeros_like(k)).to(torch.int32)


def lattice_round(x: torch.Tensor) -> torch.Tensor:
    lo = torch.round(x * 2.0) * 0.5
    mid = torch.round(x)
    hi = torch.round(x * 0.5) * 2.0
    return torch.clamp(torch.where(x < 2.0, lo, torch.where(x < 4.0, mid, hi)), max=6.0)


def lattice_code(v: torch.Tensor) -> torch.Tensor:
    return torch.where(v < 2.0, v * 2.0, torch.where(v < 4.0, v + 2.0, v * 0.5 + 4.0)).to(torch.int64)


def quantize_mxfp4(w: torch.Tensor, rule: str = "ceil", row_chunk: int = 256, max_down: int = 2):
    R, C = w.shape
    assert C % 32 == 0 and rule in ("ceil", "mse")
    codes = torch.empty((R, C // 2), dtype=torch.uint8)
    ebytes = torch.empty((R, C // 32), dtype=torch.uint8)
    sq_err = 0.0
    sq_ref = 0.0
    for r0 in range(0, R, row_chunk):
        r1 = min(R, r0 + row_chunk)
        g = w[r0:r1].to(torch.float32).reshape(r1 - r0, C // 32, 32)
        ag = g.abs()
        amax = ag.amax(dim=-1)
        k0 = ceil_log2_k(amax)
        k0 = torch.clamp(k0 + 127, 1, 254) - 127
        if rule == "ceil":
            best_k = k0
        else:
            best_k, best_err = k0, None
            for d in range(0, -max_down - 1, -1):
                k = torch.clamp(k0 + d + 127, 1, 254) - 127
                inv = torch.ldexp(torch.ones_like(k, dtype=torch.float32), -k).unsqueeze(-1)
                a = ag * inv
                err = ((a - lattice_round(a)) ** 2).sum(dim=-1) * torch.ldexp(torch.ones_like(k, dtype=torch.float32), 2 * k)
                if best_err is None:
                    best_err = err
                else:
                    better = err < best_err
                    best_err = torch.where(better, err, best_err)
                    best_k = torch.where(better, k, best_k)
        scale = torch.ldexp(torch.ones_like(best_k, dtype=torch.float32), best_k).unsqueeze(-1)
        a = ag / scale
        v = lattice_round(a)
        code = lattice_code(v)
        nib = (code + torch.where(torch.signbit(g), 8, 0)).reshape(r1 - r0, C)
        codes[r0:r1] = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
        ebytes[r0:r1] = (best_k + 127).to(torch.uint8)
        d = ag - v * scale
        sq_err += float((d.double() ** 2).sum())
        sq_ref += float((g.double() ** 2).sum())
    return codes, ebytes, sq_err, sq_ref


def swizzle_plane32(e_bytes: torch.Tensor) -> torch.Tensor:
    R, G = e_bytes.shape
    assert R % 128 == 0 and G % 4 == 0
    return (
        e_bytes.reshape(R // 128, 4, 32, G // 4, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(-1)
    )


def unswizzle_plane32(stored: torch.Tensor, R: int, G: int) -> torch.Tensor:
    return (
        stored.reshape(R // 128, G // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(R, G)
    )


def v2_geometry(R: int, C: int) -> dict:
    codes_bytes = R * C // 2
    scale_off = (codes_bytes + 255) // 256 * 256
    plane_bytes = R * C // 32
    return {
        "codes_bytes": codes_bytes,
        "scale_off": scale_off,
        "plane_bytes": plane_bytes,
        "divisor_off": scale_off + plane_bytes,
        "bytes": scale_off + plane_bytes + 4,
    }


def build_payload_v2(codes: torch.Tensor, e_bytes: torch.Tensor) -> bytes:
    R, half = codes.shape
    C = half * 2
    geo = v2_geometry(R, C)
    out = bytearray(geo["bytes"])
    out[: geo["codes_bytes"]] = codes.numpy().tobytes()
    out[geo["scale_off"] : geo["scale_off"] + geo["plane_bytes"]] = swizzle_plane32(e_bytes).numpy().tobytes()
    out[geo["divisor_off"] : geo["divisor_off"] + 4] = struct.pack("<f", 1.0)
    return bytes(out)


def decode_payload_v2(payload: bytes, R: int, C: int, rows: slice | None = None) -> torch.Tensor:
    geo = v2_geometry(R, C)
    buf = np.frombuffer(payload, dtype=np.uint8)
    codes = torch.from_numpy(buf[: geo["codes_bytes"]].copy()).reshape(R, C // 2)
    plane = torch.from_numpy(buf[geo["scale_off"] : geo["scale_off"] + geo["plane_bytes"]].copy())
    e = unswizzle_plane32(plane, R, C // 32)
    div = struct.unpack("<f", payload[geo["divisor_off"] : geo["divisor_off"] + 4])[0]
    sl = rows or slice(0, R)
    cc, ee = codes[sl], e[sl]
    lat = _lattice()
    lo, hi = (cc & 0xF).long(), (cc >> 4).long()
    out = torch.empty((cc.shape[0], C), dtype=torch.float32)

    def dec(n):
        mag = lat[n & 7]
        return torch.where((n & 8) != 0, -mag, mag)

    out[:, 0::2], out[:, 1::2] = dec(lo), dec(hi)
    scale = torch.ldexp(torch.ones(ee.shape, dtype=torch.float32), ee.int() - 127)
    return (out.reshape(cc.shape[0], C // 32, 32) * scale.unsqueeze(-1)).reshape(cc.shape[0], C) / div


Q3_QMIN, Q3_QMAX, Q3_GROUP = -4, 3, 64
Q3_MULTS = (1.0, 0.85, 0.75, 0.65)


def quantize_q3(w: torch.Tensor, rule: str = "mse", row_chunk: int = 512, mults=Q3_MULTS, refine: int = 2):
    from tools.convert.common.quantize import canonical_scale_words

    N, K = w.shape
    assert K % Q3_GROUP == 0 and rule in ("canon", "mse")
    G = K // Q3_GROUP
    codes_out = torch.empty((N, G, Q3_GROUP), dtype=torch.int8)
    scales_out = torch.empty((N, G), dtype=torch.float16)
    sq_err = sq_ref = 0.0
    cands = (1.0,) if rule == "canon" else tuple(mults)
    for r0 in range(0, N, row_chunk):
        r1 = min(N, r0 + row_chunk)
        xg = w[r0:r1].to(torch.float32).reshape(r1 - r0, G, Q3_GROUP)
        max_abs = xg.abs().amax(dim=-1)
        best_err = best_codes = best_scale = best_deq = None
        for m in cands:
            scale16, recip = canonical_scale_words(max_abs * m, Q3_QMAX)
            codes = torch.clamp(torch.round(xg * recip.unsqueeze(-1)), Q3_QMIN, Q3_QMAX)
            deq = codes * scale16.float().unsqueeze(-1)
            err = ((xg - deq) ** 2).sum(dim=-1)
            if best_err is None:
                best_err, best_codes, best_scale, best_deq = err, codes, scale16, deq
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
                best_scale = torch.where(better, scale16, best_scale)
                best_deq = torch.where(better.unsqueeze(-1), deq, best_deq)
        if rule == "mse":
            for _ in range(refine):
                num = (xg * best_codes).sum(dim=-1)
                den = (best_codes * best_codes).sum(dim=-1).clamp_min(1e-12)
                s16 = (num / den).to(torch.float16)
                s16 = torch.where(s16 > 0, s16, best_scale)
                recip = (1.0 / s16.double()).float()
                c2 = torch.clamp(torch.round(xg * recip.unsqueeze(-1)), Q3_QMIN, Q3_QMAX)
                e2 = ((xg - c2 * s16.float().unsqueeze(-1)) ** 2).sum(dim=-1)
                better = e2 < best_err
                best_err = torch.where(better, e2, best_err)
                best_codes = torch.where(better.unsqueeze(-1), c2, best_codes)
                best_scale = torch.where(better, s16, best_scale)
        codes_out[r0:r1] = best_codes.to(torch.int8)
        scales_out[r0:r1] = best_scale
        sq_err += float(best_err.double().sum())
        sq_ref += float((xg.double() ** 2).sum())
    return codes_out, scales_out, sq_err, sq_ref


def encode_q3_payload(codes: torch.Tensor, scales: torch.Tensor, shape) -> bytes:
    from tools.artifact.layouts import encode_row_split
    from tools.artifact.numeric import Q3G64_F16S

    return encode_row_split(codes, scales, Q3G64_F16S, shape)


def decode_q3_payload(payload: bytes, shape) -> torch.Tensor:
    from tools.artifact.layouts import dequantize_row_split

    return dequantize_row_split(payload, "Q3G64_F16S", shape, dtype=torch.float32)


def _e4m3_table() -> torch.Tensor:
    t = torch.empty(256, dtype=torch.float32)
    for b in range(256):
        s, e, m = (b >> 7) & 1, (b >> 3) & 0xF, b & 7
        v = (m / 8.0) * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
        if e == 15 and m == 7:
            v = float("nan")
        t[b] = -v if s else v
    return t


def decode_nvfp4_rows(payload: np.ndarray | bytes, R: int, C: int, nrows: int, row_ids=None) -> torch.Tensor:
    from tools.artifact.layouts import block_scale_geometry, unswizzle_nvfp4_scales

    g = block_scale_geometry("NVFP4", (R, C))
    buf = np.frombuffer(payload, dtype=np.uint8) if not isinstance(payload, np.ndarray) else payload
    sel = slice(0, nrows) if row_ids is None else np.asarray(row_ids, dtype=np.int64)
    if row_ids is not None:
        nrows = len(sel)
    codes = torch.from_numpy(buf[: g.code_plane_bytes].reshape(R, C // 2)[sel].copy())
    stored = torch.from_numpy(buf[g.scale_plane_offset : g.scale_plane_offset + g.scale_plane_bytes].copy())
    scales = unswizzle_nvfp4_scales(stored, (R, C))[sel]
    G = struct.unpack("<f", bytes(buf[g.weight_divisor_offset : g.weight_divisor_offset + 4]))[0]
    sd = _e4m3_table()[scales.long()]
    lat = _lattice()

    def dec(n):
        mag = lat[n & 7]
        return torch.where((n & 8) != 0, -mag, mag)

    out = torch.empty((nrows, C), dtype=torch.float32)
    out[:, 0::2], out[:, 1::2] = dec((codes & 0xF).long()), dec((codes >> 4).long())
    return (out.reshape(nrows, C // 16, 16) * sd.unsqueeze(-1)).reshape(nrows, C) / G


def served_requant_values(w_nv: torch.Tensor) -> torch.Tensor:
    codes, e, _, _ = quantize_mxfp4(w_nv, "ceil")
    return decode_payload_v2(build_payload_v2(codes, e), w_nv.shape[0], w_nv.shape[1])


def md5_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_container(path: Path):
    with path.open("rb") as f:
        magic, jlen = PREFIX.unpack(f.read(PREFIX.size))
        if magic not in (MAGIC, LEGACY_MAGIC):
            raise SystemExit(f"{path}: magic {magic!r} is not STARLIGHT v2")
        directory = json.loads(f.read(jlen))
    payload_offset = (PREFIX.size + jlen + PAYLOAD_ALIGNMENT - 1) // PAYLOAD_ALIGNMENT * PAYLOAD_ALIGNMENT
    return directory, payload_offset


MTP_LINEARS = (
    "mtp/input_projection",
    "mtp/layer/attention/query_key_gate_value",
    "mtp/layer/attention/output",
    "mtp/layer/mlp/gate_up",
    "mtp/layer/mlp/down",
)


def target_tensors(directory: dict, classes=TEXT_CLASSES, with_output_head=False, layers=None, with_mtp=False):
    out = []
    for o in directory["objects"]:
        if o.get("kind") != "tensor" or o.get("format") != "NVFP4":
            continue
        n = o["name"]
        if n.startswith("mtp/"):
            if with_mtp and n in MTP_LINEARS:
                out.append(o)
            continue
        if not n.startswith("text/"):
            continue
        if n == "text/output_head":
            if with_output_head:
                out.append(o)
            continue
        if not any(n.endswith(c) for c in classes):
            continue
        if layers is not None:
            try:
                li = int(n.split("/")[2])
            except (IndexError, ValueError):
                continue
            if li not in layers:
                continue
        out.append(o)
    return out


def rel_rms(a: torch.Tensor, ref: torch.Tensor) -> float:
    num = float(((a.double() - ref.double()) ** 2).sum())
    den = float((ref.double() ** 2).sum())
    return math.sqrt(num / den) if den > 0 else 0.0


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def selftest() -> int:
    torch.manual_seed(7)
    ok = True

    def check(cond: bool, msg: str):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg)
        ok &= bool(cond)

    xs = torch.cat([torch.rand(20000) * 7.0, torch.tensor(list(_MIDS) + list(E2M1_MAG) + [6.5, 100.0])])
    got = e2m1_encode_mag(xs)
    exp = []
    for v in xs.tolist():
        best, bd = 0, abs(v - E2M1_MAG[0])
        for i in range(1, 8):
            d = abs(v - E2M1_MAG[i])
            if d < bd or (d == bd and i % 2 == 0):
                best, bd = i, d
        exp.append(best)
    check(got.tolist() == exp, "e2m1_encode_mag == brute-force nearest, ties-to-even code (20k + exact mids)")
    lat_t = torch.tensor(E2M1_MAG)
    check(torch.equal(lattice_round(xs), lat_t[got]), "lattice_round (arithmetic) == bucketize reference, incl. every exact midpoint")
    check(torch.equal(lattice_code(lattice_round(xs)), got), "lattice_code(lattice_round(x)) == e2m1_encode_mag(x)")

    am = torch.tensor([6.0, 12.0, 3.0, 6.0000005, 5.9999995, 0.0, 1.0, 0.75])
    k = ceil_log2_k(am).tolist()
    check(k == [0, 1, -1, 1, 0, 0, -2, -3], f"ceil_log2_k edge cases {k}")

    R, C = 256, 512
    w = torch.randn(R, C) * 0.02
    for rule in ("ceil", "mse"):
        codes, e, sq_err, sq_ref = quantize_mxfp4(w, rule)
        pay = build_payload_v2(codes, e)
        geo = v2_geometry(R, C)
        check(len(pay) == geo["bytes"] == geo["scale_off"] + R * C // 32 + 4, f"v2 payload size ({rule}) == rebake expectation")
        dec = decode_payload_v2(pay, R, C)
        check(abs(rel_rms(dec, w) - math.sqrt(sq_err / sq_ref)) < 1e-6, f"decode(payload) relRMS == quantizer relRMS ({rule}) {rel_rms(dec, w):.4f}")
        plane = swizzle_plane32(e)
        check(torch.equal(unswizzle_plane32(plane, R, C // 32), e), f"plane swizzle roundtrip ({rule})")

    _, _, e_ceil, ref = quantize_mxfp4(w, "ceil")
    _, _, e_mse, _ = quantize_mxfp4(w, "mse")
    check(e_mse <= e_ceil + 1e-12 and e_mse < e_ceil, f"mse relRMS {math.sqrt(e_mse/ref):.4f} < ceil {math.sqrt(e_ceil/ref):.4f}")

    lat = torch.tensor(E2M1_MAG)
    grid = (lat[torch.randint(0, 8, (128, 128))] * torch.where(torch.rand(128, 128) < 0.5, -1.0, 1.0)) * 0.25
    grid[:, ::32] = 6.0 * 0.25
    codes, e, _, _ = quantize_mxfp4(grid, "ceil")
    check(torch.equal(decode_payload_v2(build_payload_v2(codes, e), 128, 128), grid), "lattice-exact input reproduces exactly")

    from tools.artifact.numeric import Q3G64_F16S
    from tools.convert.qwen3_8_27b.convert_iq3 import quantize_rowsplit

    wq = torch.randn(128, 256) * 0.03
    wq[5, :64] = 0.0
    qt = quantize_rowsplit(wq, Q3G64_F16S)
    c_can, s_can, e_can, ref_q = quantize_q3(wq, "canon")
    check(torch.equal(c_can, qt.codes) and torch.equal(s_can, qt.scales), "q3 canon == convert_iq3.quantize_rowsplit (codes+scales bit-exact)")
    c_m, s_m, e_m, _ = quantize_q3(wq, "mse")
    check(e_m < e_can, f"q3 mse relRMS {math.sqrt(e_m/ref_q):.4f} < canon {math.sqrt(e_can/ref_q):.4f}")
    blob = encode_q3_payload(c_m, s_m, (128, 256))
    check(abs(rel_rms(decode_q3_payload(blob, (128, 256)), wq) - math.sqrt(e_m / ref_q)) < 1e-5, "q3 encode->decode relRMS == quantizer relRMS")

    import shutil
    import subprocess
    import tempfile

    gxx = shutil.which("g++")
    if gxx:
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "mxfp4_direct_tool"
            src = REPO_ROOT / "tools/convert/qwen3_8_27b/mxfp4_direct_tool.cpp"
            r = subprocess.run([gxx, "-std=c++20", "-O2", f"-I{REPO_ROOT/'src'}", f"-I{REPO_ROOT/'include'}", str(src), "-o", str(exe), "-pthread"], capture_output=True, text=True)
            if r.returncode != 0:
                check(False, "oracle compile: " + r.stderr[:300])
            else:
                Rr, Cc = 128, 128
                ww = (torch.randn(Rr, Cc) * 0.03)
                ww[3, 5] = 0.75 * 2.0 ** -6
                ww[9, :32] = 0.0
                proc = subprocess.run([str(exe)], input=struct.pack("<II", Rr, Cc) + ww.numpy().astype("<f4").tobytes(), capture_output=True)
                out = proc.stdout
                oob = out[0]
                payload = out[1:]
                codes_ref = np.frombuffer(payload[: Rr * Cc // 2], dtype=np.uint8).reshape(Rr, Cc // 2)
                codes_me, e_me, _, _ = quantize_mxfp4(ww, "ceil")
                check(np.array_equal(codes_ref, codes_me.numpy()), f"codes == C++ loader-math oracle (oob={oob})")
    else:
        print("SKIP oracle (no g++)")
    d7 = {"objects": [{"kind": "tensor", "name": n, "format": "NVFP4"} for n in MTP_LINEARS]
          + [{"kind": "tensor", "name": "mtp/layer/attention/query_norm", "format": "NVFP4"},
             {"kind": "tensor", "name": "text/layers/3/mlp/down", "format": "NVFP4"}]}
    got_off = {o["name"] for o in target_tensors(d7)}
    got_on = {o["name"] for o in target_tensors(d7, with_mtp=True)}
    check(got_off == {"text/layers/3/mlp/down"}, "target_tensors without with_mtp never selects an mtp/ tensor")
    check(got_on == set(MTP_LINEARS) | {"text/layers/3/mlp/down"}, "target_tensors(with_mtp) selects exactly the 5 MTP linears (+ the text tensor), not a norm")
    d7b = {"objects": [{"kind": "tensor", "name": n, "format": "MXFP4V2"} for n in MTP_LINEARS]}
    check(target_tensors(d7b, with_mtp=True) == [], "an MTP linear that is already MXFP4V2 is not re-baked (idempotent)")
    check(native_recipe_names("mtp/layer/attention/query_key_gate_value") == ["mtp/layer/attention/query_key_gate_value"],
          "mtp/ names are single native recipes (never split)")
    check(native_recipe_names("text/layers/3/attention/query_key_gate_value") == ["text/layers/3/attention/query_key", "text/layers/3/attention/gate_value"],
          "text attention fused name still splits into its two native parts")
    from tools.convert.qwen3_6_27b import recipe as _native_recipe

    missing = [n for n in MTP_LINEARS if n not in _native_recipe.RECIPES_BY_NAME]
    check(not missing, f"every MTP linear has a native BF16 recipe (missing: {missing})")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def probe(base: Path, names: list[str], rows: int, reader) -> int:
    directory, poff = parse_container(base)
    by_name = {o["name"]: o for o in directory["objects"] if o.get("kind") == "tensor"}
    mm = np.memmap(base, dtype=np.uint8, mode="r")
    print(f"{'tensor':48s} {'nv>bf16':>8s} {'cos':>7s} {'served':>8s} {'d-ceil':>8s} {'d-mse':>8s}  (relRMS vs BF16, first {rows} rows)")
    agg = {"served": [0.0, 0.0], "ceil": [0.0, 0.0], "mse": [0.0, 0.0], "nv": [0.0, 0.0]}
    for n in names:
        o = by_name[n]
        R, C = o["shape"]
        w_bf = materialize_bf16(n, reader)
        assert tuple(w_bf.shape) == (R, C), (n, w_bf.shape, (R, C))
        w = w_bf[:rows].to(torch.float32)
        pay = mm[poff + o["offset"] : poff + o["offset"] + o["bytes"]]
        w_nv = decode_nvfp4_rows(pay, R, C, rows)
        c = cosine(w_nv, w)
        e_nv = rel_rms(w_nv, w)
        w_srv = served_requant_values(w_nv)
        e_srv = rel_rms(w_srv, w)
        cd, ed, _, _ = quantize_mxfp4(w, "ceil")
        e_ceil = rel_rms(decode_payload_v2(build_payload_v2(cd, ed), rows, C), w)
        cm, em, _, _ = quantize_mxfp4(w, "mse")
        e_mse = rel_rms(decode_payload_v2(build_payload_v2(cm, em), rows, C), w)
        print(f"{n:48s} {e_nv:8.4f} {c:7.4f} {e_srv:8.4f} {e_ceil:8.4f} {e_mse:8.4f}", flush=True)
        for key, e in (("nv", e_nv), ("served", e_srv), ("ceil", e_ceil), ("mse", e_mse)):
            den = float((w.double() ** 2).sum())
            agg[key][0] += (e * e) * den
            agg[key][1] += den
    print("pooled relRMS:", {k: round(math.sqrt(v[0] / v[1]), 4) for k, v in agg.items() if v[1] > 0})
    return 0


def probe_q3(base: Path, layers: list[int], rows: int, reader) -> int:
    directory, poff = parse_container(base)
    by_name = {o["name"]: o for o in directory["objects"] if o.get("kind") == "tensor"}
    mm = np.memmap(base, dtype=np.uint8, mode="r")
    print(f"{'tensor':36s} {'rows':>14s} {'served-q3':>9s} {'canon':>8s} {'mse':>8s}  (relRMS vs BF16)")
    agg = {"served": [0.0, 0.0], "canon": [0.0, 0.0], "mse": [0.0, 0.0]}
    for li in layers:
        n = f"text/layers/{li}/mlp/gate_up"
        o = by_name[n]
        R, C = o["shape"]
        w_bf = materialize_bf16(n, reader)
        served = decode_q3_payload(bytes(mm[poff + o["offset"] : poff + o["offset"] + o["bytes"]]), (R, C))
        for lo in (0, R // 2):
            sl = slice(lo, lo + rows)
            w = w_bf[sl].to(torch.float32)
            e_srv = rel_rms(served[sl], w)
            _, _, ec, ref = quantize_q3(w, "canon")
            _, _, em, _ = quantize_q3(w, "mse")
            den = ref
            print(f"{n:36s} {lo:6d}:{lo+rows:<7d} {e_srv:9.4f} {math.sqrt(ec/ref):8.4f} {math.sqrt(em/ref):8.4f}", flush=True)
            agg["served"][0] += e_srv ** 2 * den
            agg["served"][1] += den
            agg["canon"][0] += ec
            agg["canon"][1] += ref
            agg["mse"][0] += em
            agg["mse"][1] += ref
    print("pooled relRMS:", {k: round(math.sqrt(v[0] / v[1]), 4) for k, v in agg.items() if v[1] > 0})
    return 0


def probe_keepset(base: Path, reader, count: int = 48) -> int:
    directory, poff = parse_container(base)
    keep = load_keep_arr(base, directory, poff)
    n_added = OFFICIAL_ADDED_LAST - OFFICIAL_ADDED_FIRST + 1
    n_kept = len(keep) - n_added
    by_name = {o["name"]: o for o in directory["objects"] if o.get("kind") == "tensor"}
    mm = np.memmap(base, dtype=np.uint8, mode="r")
    rng = np.random.default_rng(1234)
    rows = np.unique(np.concatenate([np.arange(0, 8), rng.choice(n_kept - 1, count, replace=False), np.arange(n_kept - 2, len(keep) - 1)]))
    print(f"keep-set: {len(keep)} rows, kept {n_kept}, added {n_added}; probing {len(rows)} rows per tensor", flush=True)
    rc = 0
    for name, floor in (("text/output_head", 0.98), ("text/token_embedding", 0.90)):
        o = by_name[name]
        R, C = o["shape"]
        pay = mm[poff + o["offset"] : poff + o["offset"] + o["bytes"]]
        if o["format"] == "NVFP4":
            served = decode_nvfp4_rows(pay, R, C, 0, row_ids=rows)
        else:
            served = decode_q3_payload(bytes(pay), (R, C))[torch.from_numpy(rows)]
        src = reader.get_rows(PRUNED_SOURCE[name], keep[rows])
        wrong = reader.get_rows(PRUNED_SOURCE[name], keep[rows + 1])
        good, bad = [], []
        for i in range(len(rows)):
            if float(src[i].float().norm()) == 0.0:
                continue
            good.append(cosine(served[i], src[i].float()))
            bad.append(cosine(served[i], wrong[i].float()))
        gmin, bmax, margin = min(good), max(bad), min(g - b for g, b in zip(good, bad))
        verdict = "PASS" if gmin >= floor and margin >= 0.15 else "FAIL"
        rc |= verdict != "PASS"
        print(f"  {name:22s} {o['format']:10s} rows tested {len(good)}: cos(correct) min {gmin:.4f} mean {sum(good)/len(good):.4f} | cos(shifted) max {bmax:.4f}, min margin {margin:.3f}  [{verdict}] (floor {floor})", flush=True)
    return rc


PRUNED_SOURCE = {
    "text/output_head": "lm_head.weight",
    "text/token_embedding": "model.language_model.embed_tokens.weight",
}
OFFICIAL_ADDED_FIRST, OFFICIAL_ADDED_LAST = 248044, 248076


def load_keep_arr(base: Path, directory: dict, poff: int) -> np.ndarray:
    ent = next(o for o in directory["objects"] if o["name"] == "frontend/tokenizer.json")
    with base.open("rb") as f:
        f.seek(poff + ent["offset"])
        pruned = json.loads(f.read(ent["bytes"]))
    url = f"https://huggingface.co/{SOURCE_REPO}/resolve/{SOURCE_REVISION}/tokenizer.json"
    with urllib.request.urlopen(url, timeout=120) as r:
        official = json.loads(r.read())
    inv = {i: t for t, i in pruned["model"]["vocab"].items()}
    n_kept = len(inv)
    assert sorted(inv) == list(range(n_kept)), "pruned vocab ids are not contiguous 0..n-1"
    ovocab = official["model"]["vocab"]
    old = np.empty(n_kept + len(pruned["added_tokens"]), dtype=np.int64)
    for n in range(n_kept):
        old[n] = ovocab[inv[n]]
    oadded = {a["content"]: a["id"] for a in official["added_tokens"]}
    for a in pruned["added_tokens"]:
        old[a["id"]] = oadded[a["content"]]
    assert np.all(np.diff(old[:n_kept]) > 0), "kept rows are not in ascending old-id order"
    assert list(old[n_kept:]) == list(range(OFFICIAL_ADDED_FIRST, OFFICIAL_ADDED_LAST + 1)), "added block != official 248044..248076"
    return old


def materialize_any(name: str, reader, keep_arr, rows_out: int | None = None) -> torch.Tensor:
    if name in PRUNED_SOURCE:
        full = reader.get(PRUNED_SOURCE[name])
        R = rows_out
        out = torch.zeros((R, full.shape[1]), dtype=full.dtype)
        out[: len(keep_arr)] = full.index_select(0, torch.from_numpy(keep_arr))
        return out
    return materialize_bf16(name, reader)


def q3_gateup_targets(directory: dict, layers=None):
    out = []
    for o in directory["objects"]:
        n = o["name"]
        if o.get("kind") == "tensor" and o.get("format") == "Q3G64_F16S" and n.startswith("text/layers/") and n.endswith("mlp/gate_up"):
            if layers is not None and int(n.split("/")[2]) not in layers:
                continue
            out.append(o)
    return out


def bake(args) -> int:
    base, out = Path(args.base), Path(args.out)
    directory, poff = parse_container(base)
    base_md5 = md5_file(base) if not args.skip_md5 else "skipped"
    layers = set(range(int(args.layers.split(":")[0]), int(args.layers.split(":")[1]))) if args.layers else None
    targets = target_tensors(directory, with_output_head=args.output_head, layers=layers, with_mtp=args.mtp)
    q3 = q3_gateup_targets(directory, layers) if args.gateup != "keep" else []
    if args.embedding != "keep":
        q3 += [o for o in directory["objects"] if o["name"] == "text/token_embedding" and o.get("format") == "Q3G64_F16S"]
    if args.limit:
        targets, q3 = targets[: args.limit], q3[: args.limit]
    names = {o["name"] for o in targets}
    q3names = {o["name"] for o in q3}
    todo = [o["name"] for o in directory["objects"] if o["name"] in names | q3names]
    print(f"base {base} md5 {base_md5[:8]}; MXFP4V2 targets {len(names)} (rule={args.rule}); Q3 gate_up targets {len(q3names)} (gateup={args.gateup})", flush=True)

    reader = LocalSafetensors(args.source_dir) if args.source_dir else RemoteSafetensors()
    keep_arr = None
    if args.output_head or args.embedding != "keep":
        keep_arr = load_keep_arr(base, directory, poff)
        print(f"keep-set rebuilt: {len(keep_arr)} rows (old ids {keep_arr[0]}..{keep_arr[-1]})", flush=True)
    rows_of = {o["name"]: (o["shape"][0] if o.get("shape") else 0) for o in directory["objects"] if o.get("kind") == "tensor"}
    new_dir = json.loads(json.dumps(directory))
    new_dir["identity"]["weights_id"] = "mxfp4v2"
    for no in new_dir["objects"]:
        if no["name"] in names and no.get("kind") == "tensor":
            R, C = no["shape"]
            no["format"] = "MXFP4V2"
            no["layout"] = "blockscale-k32-m128x4-v1"
            no["bytes"] = v2_geometry(R, C)["bytes"]
    cursor = 0
    for no in new_dir["objects"]:
        if "offset" in no:
            align = 1 if no.get("kind") == "resource" else OBJ_ALIGN
            cursor = (cursor + align - 1) // align * align
            no["offset"] = cursor
            cursor += no["bytes"]
    out_json = json.dumps(new_dir, ensure_ascii=False, separators=(",", ":")).encode()
    new_poff = (PREFIX.size + len(out_json) + PAYLOAD_ALIGNMENT - 1) // PAYLOAD_ALIGNMENT * PAYLOAD_ALIGNMENT
    total = new_poff + cursor
    st = os.statvfs(out.parent)
    free = st.f_bavail * st.f_frsize
    print(f"output {total/1e9:.3f} GB; free on {out.parent}: {free/1e9:.1f} GB", flush=True)
    if free < total + (2 << 30):
        raise SystemExit("not enough free space for output + 2 GiB margin (disk law: check df first)")

    part = Path(str(out) + ".partial")
    old_by_name = {o["name"]: o for o in directory["objects"]}
    mm = np.memmap(base, dtype=np.uint8, mode="r")
    stats: dict[str, dict] = {}
    t0 = time.time()
    pool = cf.ThreadPoolExecutor(max_workers=args.fetchers)
    futs: dict[str, cf.Future] = {}

    def ensure(i: int):
        for j in range(i, min(len(todo), i + args.prefetch)):
            if todo[j] not in futs:
                futs[todo[j]] = pool.submit(materialize_any, todo[j], reader, keep_arr, rows_of[todo[j]])

    with part.open("wb") as dst:
        dst.write(PREFIX.pack(MAGIC, len(out_json)))
        dst.write(out_json)
        dst.truncate(total)
        done = 0
        for no in new_dir["objects"]:
            if "offset" not in no:
                continue
            o = old_by_name[no["name"]]
            dst.seek(new_poff + no["offset"])
            n = no["name"]
            if n in names or n in q3names:
                ensure(todo.index(n))
                w_bf = futs.pop(n).result()
                R, C = no["shape"]
                assert tuple(w_bf.shape) == (R, C), (n, tuple(w_bf.shape), (R, C))
                pay = mm[poff + o["offset"] : poff + o["offset"] + o["bytes"]]
                vr = args.verify_rows
                if n in names:
                    cs = cosine(decode_nvfp4_rows(pay, R, C, vr), w_bf[:vr].to(torch.float32))
                    thr = 0.98
                else:
                    cs = cosine(decode_q3_payload(bytes(pay), (R, C))[:vr], w_bf[:vr].to(torch.float32))
                    thr = 0.90
                if cs < thr:
                    raise SystemExit(f"MAPPING PROOF FAILED {n}: cos(base dequant, BF16 source) = {cs:.4f} < {thr}")
                if n in names:
                    codes, e, sq_err, sq_ref = quantize_mxfp4(w_bf, args.rule)
                    payload = build_payload_v2(codes, e)
                    kind = "mxfp4v2"
                else:
                    rule3 = args.embedding if n == "text/token_embedding" else args.gateup
                    c3, s3, sq_err, sq_ref = quantize_q3(w_bf, rule3)
                    payload = encode_q3_payload(c3, s3, (R, C))
                    kind = ("q3g64-embedding-" if n == "text/token_embedding" else "q3g64-") + rule3
                assert len(payload) == no["bytes"], (n, len(payload), no["bytes"])
                dst.write(payload)
                stats[n] = {"kind": kind, "cos_vs_base": round(cs, 5), "relRMS_direct": round(math.sqrt(sq_err / sq_ref), 5)}
                done += 1
                if done % 8 == 0 or done == len(todo):
                    print(f"  [{done}/{len(todo)}] {n} {kind} relRMS {stats[n]['relRMS_direct']:.4f} cos {cs:.4f}  "
                          f"({time.time()-t0:.0f}s, fetched {reader.bytes_fetched/1e9:.1f} GB)", flush=True)
                del w_bf, payload
            else:
                remaining = o["bytes"]
                src_off = poff + o["offset"]
                pos = 0
                while remaining > 0:
                    k = min(1 << 22, remaining)
                    dst.write(mm[src_off + pos : src_off + pos + k].tobytes())
                    pos += k
                    remaining -= k
    pool.shutdown()
    part.rename(out)
    print(f"wrote {out} ({out.stat().st_size/1e9:.3f} GB) in {time.time()-t0:.0f}s", flush=True)

    vd, _ = parse_container(out)
    for o in vd["objects"]:
        if "offset" in o:
            align = 1 if o.get("kind") == "resource" else OBJ_ALIGN
            assert o["offset"] % align == 0, o["name"]
    fm: dict[str, int] = {}
    for o in vd["objects"]:
        if o.get("kind") == "tensor":
            fm[o["format"]] = fm.get(o["format"], 0) + 1
    print("formats:", fm)
    prov = {
        "tool": "tools/convert/qwen3_8_27b/mxfp4_direct_bake.py",
        "rule": args.rule,
        "gateup": args.gateup,
        "embedding": args.embedding,
        "output_head": bool(args.output_head),
        "mtp": bool(args.mtp),
        "base": {"path": str(base), "md5": base_md5, "size": base.stat().st_size},
        "source": {"repo": SOURCE_REPO, "revision": SOURCE_REVISION, "dir": args.source_dir},
        "out": {"path": str(out), "size": out.stat().st_size},
        "identity": vd["identity"],
        "law": "BF16 -> MXFP4V2 / Q3G64 single quantization (golden rule 1); all other objects byte-copied from base",
        "tensors": stats,
    }
    if not args.skip_md5:
        prov["out"]["md5"] = md5_file(out)
    prov_path = out.with_suffix(".provenance.json")
    prov_path.write_text(json.dumps(prov, indent=1))
    for kind in sorted({v["kind"] for v in stats.values()}):
        ks = [v["relRMS_direct"] for v in stats.values() if v["kind"] == kind]
        print(f"{kind}: {len(ks)} tensors, mean relRMS {sum(ks)/len(ks):.4f}")
    print(f"provenance: {prov_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--probe", nargs="*", help="served tensor names to compare (needs --base)")
    ap.add_argument("--probe-q3", nargs="*", help="layer indices whose Q3 gate_up to compare (needs --base)")
    ap.add_argument("--probe-keepset", action="store_true", help="prove the rebuilt P2 keep-set against the served head/embedding rows (needs --base)")
    ap.add_argument("--base")
    ap.add_argument("--out")
    ap.add_argument("--rule", choices=("ceil", "mse"), default="mse")
    ap.add_argument("--gateup", choices=("keep", "canon", "mse"), default="keep",
                    help="re-quantize the 64 Q3G64 gate_up tensors directly from BF16 (canon = canonical law, mse = scale search)")
    ap.add_argument("--source-dir", help="local BF16 shard dir (default: HF range requests)")
    ap.add_argument("--layers", help="restrict to layer range 'a:b' (test bakes)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--output-head", action="store_true", help="also bake text/output_head (NVFP4 in base) -> MXFP4V2 from the BF16 lm_head via the rebuilt P2 keep-set")
    ap.add_argument("--mtp", action="store_true",
                    help="also bake the 5 NVFP4 MTP-head linears (mtp/input_projection, mtp/layer/attention/{query_key_gate_value,output}, mtp/layer/mlp/{gate_up,down}) -> MXFP4V2 from the BF16 mtp.* tensors "
                         "(removes the boot-time NVFP4->MXFP4 requant of every --spec mtp boot)")
    ap.add_argument("--embedding", choices=("keep", "canon", "mse"), default="keep",
                    help="re-quantize text/token_embedding (Q3G64) directly from the BF16 embed_tokens via the P2 keep-set")
    ap.add_argument("--verify-rows", type=int, default=256)
    ap.add_argument("--probe-rows", type=int, default=1024)
    ap.add_argument("--fetchers", type=int, default=4)
    ap.add_argument("--prefetch", type=int, default=6)
    ap.add_argument("--skip-md5", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.selftest:
        return selftest()
    reader = LocalSafetensors(args.source_dir) if args.source_dir else RemoteSafetensors()
    if args.probe is not None:
        return probe(Path(args.base), args.probe, args.probe_rows, reader)
    if args.probe_q3 is not None:
        return probe_q3(Path(args.base), [int(x) for x in args.probe_q3], args.probe_rows, reader)
    if args.probe_keepset:
        return probe_keepset(Path(args.base), reader)
    if not (args.base and args.out):
        ap.error("--base and --out required")
    return bake(args)


if __name__ == "__main__":
    sys.exit(main())
