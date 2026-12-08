#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from tools.convert.qwen3_8_27b import mtp_head_variants as V
from tools.convert.qwen3_8_27b.dflash2 import emit_iq_emulation as E

B = V.B
LAYOUT = "ggml-blocks-v1"
REAL = {"iq4_xs": "IQ4_XS", "iq3_s": "IQ3_S", "iq3_xxs": "IQ3_XXS"}
BLOCK_BYTES = {"IQ4_XS": 136, "IQ3_S": 110, "IQ3_XXS": 98}
BLOCK_W = 256


def quantize_rows(lib, gtype: int, x: np.ndarray, pool: ThreadPoolExecutor, block_bytes: int) -> tuple[np.ndarray, np.ndarray]:
    import ctypes
    lib.ggml_quantize_init(gtype)
    tr = lib.ggml_get_type_traits(gtype).contents
    to_float = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(tr.to_float)
    rows, k = x.shape
    if k % BLOCK_W:
        raise SystemExit("K=%d is not a multiple of %d" % (k, BLOCK_W))
    x = np.ascontiguousarray(x, dtype=np.float32)
    row_bytes = k // tr.blck_size * tr.type_size
    if row_bytes != k // BLOCK_W * block_bytes:
        raise SystemExit("ggml row is %d B, the artifact geometry says %d B" % (row_bytes, k // BLOCK_W * block_bytes))
    q = np.empty((rows, row_bytes), dtype=np.uint8)
    y = np.empty((rows, k), dtype=np.float32)
    step = 64

    def job(r0):
        r1 = min(rows, r0 + step)
        n = lib.ggml_quantize_chunk(gtype, x[r0:r1].ctypes.data, q[r0:r1].ctypes.data, 0, r1 - r0, k, None)
        if n != (r1 - r0) * row_bytes:
            raise RuntimeError("quantize wrote %d, expected %d" % (n, (r1 - r0) * row_bytes))
        for r in range(r0, r1):
            to_float(q[r].ctypes.data, y[r].ctypes.data, k)

    list(pool.map(job, range(0, rows, step)))
    return q, y


def real_rows(a, reader):
    import gguf
    rules = V.hybrid_rules(a.hybrid)
    for _, f in rules:
        if f not in REAL:
            raise SystemExit("--hybrid format %r is not an engine IQ format (%s)" % (f, ",".join(REAL)))
    if a.format not in REAL:
        raise SystemExit("--format %r is not an engine IQ format (%s)" % (a.format, ",".join(REAL)))
    pick = {n: next((f for rx, f in rules if rx.search(n)), a.format) for n in V.LINEARS}
    lib = E.ggml_lib()
    pool = ThreadPoolExecutor(max_workers=a.threads)
    out, errs = {}, {}
    for n in V.LINEARS:
        f = pick[n]
        name = REAL[f]
        w = B.materialize_bf16(n, reader).to(torch.float32)
        R, C = w.shape
        gtype = int(gguf.GGMLQuantizationType[E.GGML[f]])
        q, y = quantize_rows(lib, gtype, w.numpy(), pool, BLOCK_BYTES[name])
        errs[n] = V.rel(torch.from_numpy(y), w)
        out[n] = (name, q.tobytes())
        print("  %-44s [%d,%d] %-8s relRMS %.4f  payload %.1f MiB" % (n, R, C, name, errs[n], len(out[n][1]) / 2**20), flush=True)
    return out, errs, pick


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--src", default="/home/alice/models/mtp27b/mtp_head_bf16.safetensors")
    ap.add_argument("--format", required=True, help="iq4_xs | iq3_s | iq3_xxs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hybrid", default="", help="REGEX=fmt[,REGEX=fmt...]: linears whose name matches take that format instead of --format (e.g. 'mlp=iq3_s')")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    try:
        os.nice(10)
    except OSError:
        pass
    torch.set_num_threads(a.threads)
    src, dst = Path(a.artifact), Path(a.out)
    if dst.exists():
        raise SystemExit("refusing: %s exists (never overwritten)" % dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    need = src.stat().st_size + (2 << 30)
    if shutil.disk_usage(dst.parent).free < need:
        raise SystemExit("refusing: %s has %.1f GiB free, need %.1f" % (dst.parent, shutil.disk_usage(dst.parent).free / 2**30, need / 2**30))
    reader = V.LocalReader(a.src)
    t0 = time.time()
    rows, errs, pick = real_rows(a, reader)
    partial = dst.with_name(dst.name + ".partial")
    if partial.exists():
        partial.unlink()
    with Artifact.open(src) as art:
        ident = ArtifactIdentity(art.identity.model_id, art.identity.weights_id)
        names = {o.name for o in art.objects}
        missing = [n for n in V.LINEARS if n not in names]
        if missing:
            raise SystemExit("source artifact lacks %s" % missing)
        specs, keep = [], []
        for o in art.objects:
            if o.name in V.DIVISORS:
                continue
            if o.name in V.LINEARS:
                specs.append(TensorSpec(o.name, tuple(o.shape), rows[o.name][0], LAYOUT))
            elif isinstance(o, TensorObject):
                specs.append(TensorSpec(o.name, o.shape, o.format, o.layout))
            else:
                specs.append(ResourceSpec(o.name, o.encoding, o.bytes))
            keep.append(o)
        try:
            with ArtifactWriter(partial, ident, specs) as w:
                for o in keep:
                    w.write(o.name, rows[o.name][1] if o.name in V.LINEARS else art.payload(o))
            os.replace(partial, dst)
        except BaseException:
            if partial.exists():
                partial.unlink()
            raise
    with Artifact.open(dst) as chk:
        head = {o.name: (o.format, o.bytes) for o in chk.objects if o.name in V.LINEARS}
        print("derived artifact %s: %d objects, %d B, identity %s / %s (%.0f s)" % (dst, len(chk.objects), chk.file_bytes, chk.identity.model_id, chk.identity.weights_id, time.time() - t0))
        print("head objects: %s  (%.1f MiB)" % ({k.split("/", 1)[1]: v[0] for k, v in head.items()}, sum(v[1] for v in head.values()) / 2**20))
    dst.with_name(dst.name + ".provenance.json").write_text(json.dumps({
        "purpose": "real IQ MTP head: the 5 MTP linears as raw ggml super-blocks (ggml-blocks-v1), quantised from the BF16 source head",
        "base": str(src), "head_source": str(a.src), "format": a.format, "hybrid": a.hybrid, "format_per_linear": pick, "rel_rms_vs_bf16": errs,
        "head_bytes": {k: v[1] for k, v in head.items()},
        "dropped_objects": list(V.DIVISORS), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
