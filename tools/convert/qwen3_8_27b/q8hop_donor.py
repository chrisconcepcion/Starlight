#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[3])
KLD = os.environ.get("KLD27_TOOLS", os.path.join(REPO, "tools", "eval", "kld27"))
LLAMA = os.environ.get("KLD27_LLAMA_TREE", "/home/alice/wt-llama-dflash2")
for p in (KLD, os.path.join(LLAMA, "gguf-py"), REPO):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np
import torch
import gguf
import ggml_donor as G
from gateup_qn_donor import dequant_q8_0, parse_layers
import bf16_donor as BD


def q8_0_rows(x_f32: np.ndarray) -> np.ndarray:
    q = gguf.quants.quantize(np.ascontiguousarray(x_f32, dtype=np.float32), gguf.GGMLQuantizationType.Q8_0)
    return np.ascontiguousarray(q).reshape(x_f32.shape[0], -1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bf16-dir", required=True)
    b.add_argument("--types", required=True)
    b.add_argument("--layers", default="0-63")
    b.add_argument("--out", required=True)
    b.add_argument("--imatrix", default=BD.DEFAULT_IMATRIX)
    b.add_argument("--ref")
    b.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    types = json.load(open(a.types))
    layers = set(parse_layers(a.layers))
    src = BD.Bf16Source(a.bf16_dir)
    imat = G.load_imatrix(a.imatrix)
    lib = G.quantiser()
    ref = gguf.GGUFReader(a.ref, "r") if a.ref else None
    ref_by = {t.name: t for t in ref.tensors} if ref else {}
    todo = []
    for name, ty in types.items():
        m = re.match(r"^blk\.(\d+)\.", name)
        if not m or int(m.group(1)) not in layers:
            continue
        if BD.hf_names(name)[1] not in src.idx:
            continue
        todo.append((int(m.group(1)), name, ty))
    todo.sort()
    if not todo:
        raise SystemExit("q8hop_donor: nothing to do")
    pool = ThreadPoolExecutor(max_workers=a.threads)
    part = a.out + ".partial"
    w = gguf.GGUFWriter(part, "qwen35")
    w.add_name("q8hop_donor")
    info = {"tool": "q8hop_donor.py", "tool_sha256_16": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16], "bf16_dir": a.bf16_dir, "imatrix": a.imatrix,
            "imatrix_md5_16": hashlib.md5(open(a.imatrix, "rb").read()).hexdigest()[:16], "ggml_lib": G.LIB, "ref": a.ref, "tensors": {}}
    inited = set()
    t0 = time.time()
    tot_b = 0
    for i, (L, name, ty) in enumerate(todo):
        qt = gguf.GGMLQuantizationType[ty.upper()]
        if int(qt) not in inited:
            lib.ggml_quantize_init(int(qt))
            inited.add(int(qt))
        x_bf = src.gguf_tensor(name)
        rows, k = int(x_bf.shape[0]), int(x_bf.shape[1])
        q8 = q8_0_rows(x_bf.float().numpy())
        q8_ok = None
        if ref is not None:
            rt = ref_by[name]
            q8_ok = bool(np.array_equal(np.asarray(rt.data).reshape(rows, -1), q8))
        blk, tsz = gguf.GGML_QUANT_SIZES[qt]
        row_bytes = k // blk * tsz
        im = imat.get(name)
        out = np.empty((rows, row_bytes), dtype=np.uint8)
        for r0 in range(0, rows, 8192):
            r1 = min(rows, r0 + 8192)
            s = dequant_q8_0(q8[r0:r1], r1 - r0, k).numpy()
            out[r0:r1] = G.quantize_rows(lib, int(qt), s, im, row_bytes, pool)
        w.add_tensor(name, out, raw_dtype=qt)
        tot_b += out.nbytes
        info["tensors"][name] = {"type": ty, "bytes": int(out.nbytes), "md5_16": hashlib.md5(out.tobytes()).hexdigest()[:16], "q8_0_md5_16": hashlib.md5(q8.tobytes()).hexdigest()[:16],
                                 "q8_0_equals_reference": q8_ok}
        print("  %3d/%d  %-26s %-7s %s  (%.0f s)" % (i + 1, len(todo), name, ty, "" if q8_ok is None else ("Q8_0 == reference" if q8_ok else "Q8_0 DIFFERS from reference"), time.time() - t0), flush=True)
        del x_bf, q8
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    os.replace(part, a.out)
    info.update({"bytes": tot_b, "seconds": round(time.time() - t0, 1)})
    json.dump(info, open(a.out + ".donor.json", "w"), indent=1)
    print("written: %s (%d tensors, %.2f GB, %.0f s)" % (a.out, len(todo), tot_b / 1e9, time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
