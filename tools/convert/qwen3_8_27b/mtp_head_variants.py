#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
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
from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B
from tools.convert.qwen3_8_27b.dflash2 import emit_iq_emulation as E
from tools.convert.qwen3_8_27b.dflash2.emit_sidecar import encode_rowsplit

LINEARS = B.MTP_LINEARS
DIVISORS = tuple(n + "/input_scale_divisor" for n in LINEARS)
ROW_SPLIT = "row-split-k128-v1"


class LocalReader:

    def __init__(self, path):
        from safetensors import safe_open
        self._f = safe_open(str(path), framework="pt", device="cpu")

    def get(self, name):
        return self._f.get_tensor(name)


def rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return B.rel_rms(a, ref)


def ggml_variant(fmt: str, w: torch.Tensor, lib, pool) -> torch.Tensor:
    import gguf
    return torch.from_numpy(E.ggml_roundtrip(lib, int(gguf.GGMLQuantizationType[E.GGML[fmt]]), w.numpy(), pool))


def cmd_errors(a) -> int:
    torch.set_num_threads(a.threads)
    reader = LocalReader(a.src)
    directory, poff = B.parse_container(Path(a.artifact))
    by_name = {o["name"]: o for o in directory["objects"] if o.get("kind") == "tensor"}
    mm = np.memmap(a.artifact, dtype=np.uint8, mode="r")
    fmts = [f for f in a.formats.split(",") if f]
    lib, pool = E.ggml_lib(), ThreadPoolExecutor(max_workers=a.threads)
    cols = ["incumbent", "mxfp4_ceil", "mxfp4_mse"] + fmts
    print("%-44s" % "tensor" + "".join("%11s" % c for c in cols))
    agg = {c: [0.0, 0.0] for c in cols}
    for n in LINEARS:
        w = B.materialize_bf16(n, reader).to(torch.float32)
        R, C = w.shape
        o = by_name[n]
        if tuple(o["shape"]) != (R, C):
            raise SystemExit("%s: artifact shape %s != recipe shape %s" % (n, o["shape"], (R, C)))
        den = float((w.double() ** 2).sum())
        vals = {}
        if o["format"] == "MXFP4V2":
            pay = bytes(mm[poff + o["offset"]: poff + o["offset"] + o["bytes"]])
            vals["incumbent"] = rel(B.decode_payload_v2(pay, R, C), w)
        else:
            vals["incumbent"] = float("nan")
        for rule in ("ceil", "mse"):
            _, _, se, sr = B.quantize_mxfp4(w, rule)
            vals["mxfp4_" + rule] = math.sqrt(se / sr)
        for f in fmts:
            vals[f] = rel(ggml_variant(f, w, lib, pool), w)
        print("%-44s" % n + "".join("%11.4f" % vals[c] for c in cols), flush=True)
        for c in cols:
            if not math.isnan(vals[c]):
                agg[c][0] += vals[c] ** 2 * den
                agg[c][1] += den
    print("%-44s" % "POOLED" + "".join("%11.4f" % math.sqrt(agg[c][0] / agg[c][1]) if agg[c][1] else "%11s" % "-" for c in cols))
    return 0


def hybrid_rules(spec: str):
    import re
    rules = []
    for item in [x for x in (spec or "").split(",") if x]:
        rx, _, f = item.rpartition("=")
        if f not in E.GGML and f != "w8":
            raise SystemExit("unknown format %r in --hybrid" % f)
        rules.append((re.compile(rx), f))
    return rules


def variant_rows(a, reader, fmt: str):
    rules = hybrid_rules(getattr(a, "hybrid", None))
    pick = {n: next((f for rx, f in rules if rx.search(n)), fmt) for n in LINEARS}
    lib = E.ggml_lib() if any(f in E.GGML for f in pick.values()) else None
    pool = ThreadPoolExecutor(max_workers=a.threads)
    out, errs = {}, {}
    for n in LINEARS:
        f = pick[n]
        w = B.materialize_bf16(n, reader).to(torch.float32)
        R, C = w.shape
        y = w if f == "w8" else ggml_variant(f, w, lib, pool)
        errs[n] = rel(y, w)
        out[n] = encode_rowsplit(y.numpy(), "W8G32_F16S", 8, 32)
        print("  %-44s [%d,%d] %s relRMS %.4f  payload %.1f MiB" % (n, R, C, f, errs[n], len(out[n]) / 2**20), flush=True)
    return out, errs, pick


def cmd_swap(a) -> int:
    torch.set_num_threads(a.threads)
    src, dst = Path(a.artifact), Path(a.out)
    if dst.exists():
        raise SystemExit("refusing: %s exists (never overwritten)" % dst)
    if a.format not in E.GGML and a.format != "w8":
        raise SystemExit("unknown --format %s" % a.format)
    dst.parent.mkdir(parents=True, exist_ok=True)
    need = src.stat().st_size + (2 << 30)
    if shutil.disk_usage(dst.parent).free < need:
        raise SystemExit("refusing: %s has %.1f GiB free, need %.1f" % (dst.parent, shutil.disk_usage(dst.parent).free / 2**30, need / 2**30))
    reader = LocalReader(a.src)
    t0 = time.time()
    payloads, errs, pick = variant_rows(a, reader, a.format)
    partial = dst.with_name(dst.name + ".partial")
    if partial.exists():
        partial.unlink()
    with Artifact.open(src) as art:
        ident = ArtifactIdentity(art.identity.model_id, art.identity.weights_id)
        names = {o.name for o in art.objects}
        missing = [n for n in LINEARS if n not in names]
        if missing:
            raise SystemExit("source artifact lacks %s" % missing)
        specs, keep = [], []
        for o in art.objects:
            if o.name in DIVISORS:
                continue
            if o.name in LINEARS:
                specs.append(TensorSpec(o.name, tuple(o.shape), "W8G32_F16S", ROW_SPLIT))
            elif isinstance(o, TensorObject):
                specs.append(TensorSpec(o.name, o.shape, o.format, o.layout))
            else:
                specs.append(ResourceSpec(o.name, o.encoding, o.bytes))
            keep.append(o)
        try:
            with ArtifactWriter(partial, ident, specs) as w:
                for o in keep:
                    w.write(o.name, payloads[o.name] if o.name in LINEARS else art.payload(o))
            os.replace(partial, dst)
        except BaseException:
            if partial.exists():
                partial.unlink()
            raise
    with Artifact.open(dst) as chk:
        print("derived artifact %s: %d objects, %d B, identity %s / %s (%.0f s)" % (dst, len(chk.objects), chk.file_bytes, chk.identity.model_id, chk.identity.weights_id, time.time() - t0))
    import json
    (dst.with_name(dst.name + ".provenance.json")).write_text(json.dumps({
        "purpose": "IQ MTP head study: the 5 MTP linears replaced by W8G32 rows carrying the %s-decoded BF16 source head" % a.format,
        "base": str(src), "head_source": str(a.src), "format": a.format, "hybrid": a.hybrid, "format_per_linear": pick, "rel_rms_vs_bf16": errs,
        "dropped_objects": list(DIVISORS), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=1) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("errors")
    e.add_argument("--artifact", required=True)
    e.add_argument("--src", default="/home/alice/models/mtp27b/mtp_head_bf16.safetensors")
    e.add_argument("--formats", default="iq4_xs,iq4_nl,q4_k,iq3_s,iq3_xxs")
    e.add_argument("--threads", type=int, default=4)
    s = sub.add_parser("swap")
    s.add_argument("--artifact", required=True)
    s.add_argument("--src", default="/home/alice/models/mtp27b/mtp_head_bf16.safetensors")
    s.add_argument("--format", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--hybrid", default="", help="REGEX=fmt[,REGEX=fmt...]: linears whose name matches take that format instead of --format (e.g. 'mlp=iq3_s')")
    s.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    try:
        os.nice(10)
    except OSError:
        pass
    return cmd_errors(a) if a.cmd == "errors" else cmd_swap(a)


if __name__ == "__main__":
    sys.exit(main())
