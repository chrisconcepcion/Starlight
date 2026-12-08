import sys

import numpy as np
from gguf import quants as gq
from gguf import GGUFReader
from gguf import GGMLQuantizationType as QT

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def requant_w4g64(x: np.ndarray) -> np.ndarray:
    flat = x.reshape(-1)
    pad = (-len(flat)) % 64
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, np.float32)])
    g = flat.reshape(-1, 64).astype(np.float64)
    scale = np.max(np.abs(g), axis=1) / 8.0
    scale[scale == 0] = 1.0
    codes = np.clip(np.rint(g / scale[:, None]), -8, 7)
    return (codes * scale[:, None]).reshape(-1)[: len(x)].astype(np.float32)


def requant_nvfp4(x: np.ndarray) -> np.ndarray:
    flat = x.reshape(-1)
    pad = (-len(flat)) % 16
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, np.float32)])
    b = flat.reshape(-1, 16).astype(np.float64)
    amax = np.max(np.abs(b), axis=1)
    scale = np.zeros_like(amax)
    nz = amax > 0
    scale[nz] = amax[nz] / 6.0
    out = np.zeros_like(b)
    for i in range(16):
        col = b[:, i] / scale
        idx = np.argmin(np.abs(col[:, None] - E2M1[None, :]), axis=1)
        out[:, i] = E2M1[idx] * scale
    return out.reshape(-1)[: len(x)].astype(np.float32)


def metrics(name: str, kind: str, x: np.ndarray) -> None:
    if len(x) > 40_000_000:
        x = x[: 40_000_000]
    w4 = requant_w4g64(x)
    nv = requant_nvfp4(x)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    e_w4 = float(np.sqrt(np.mean((x.astype(np.float64) - w4.astype(np.float64)) ** 2)))
    e_nv = float(np.sqrt(np.mean((x.astype(np.float64) - nv.astype(np.float64)) ** 2)))
    print(f"{name:36s} {kind:5s} rms={rms:10.5f}  addedRMSE w4g64={e_w4:10.6f} "
          f"({e_w4 / max(rms, 1e-30) * 100:6.2f}% of rms)  nvfp4={e_nv:10.6f} "
          f"({e_nv / max(rms, 1e-30) * 100:6.2f}%)")


WANTED = {
    "fc.weight",
    "blk.0.attn_q_norm.weight",
    "blk.0.attn_norm.weight",
    "blk.0.attn_conv_base",
    "blk.0.attn_conv_proj.weight",
    "blk.0.ffn_gate.weight",
    "blk.2.ffn_down.weight",
    "selector_successor.weight",
    "selector_predecessor.weight",
    "selector_hidden.weight",
    "enc.output_norm.weight",
    "output_norm.weight",
}


def main() -> int:
    path = sys.argv[1]
    reader = GGUFReader(path)
    for t in reader.tensors:
        base = t.name
        if base not in WANTED:
            continue
        data = np.asarray(t.data)
        if t.tensor_type in (QT.F32, QT.F16, QT.BF16):
            x = data.astype(np.float32).reshape(-1)
        else:
            x = gq.dequantize(data, t.tensor_type).astype(np.float32).reshape(-1)
        metrics(base, t.tensor_type.name, x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
