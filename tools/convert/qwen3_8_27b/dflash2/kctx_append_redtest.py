#!/usr/bin/env python3
import json, struct, sys
import numpy as np

def bf16(a):
    return np.frombuffer((np.asarray(a, dtype=np.uint32) << 16).tobytes(), dtype=np.float32)

def main() -> int:
    if len(sys.argv) < 6:
        print("RED: missing inputs —", "usage: kctx_append_redtest.py <fused> <sidecar.json> <sidecar.bin> <pool_dump> <positions.json>")
        return 1
    fused_p, sj_p, sb_p, pool_p, pos_p = sys.argv[1:6]
    try:
        fused = bf16(np.fromfile(fused_p, dtype=np.uint16)).reshape(5120, -1)
        man = json.load(open(sj_p))
        rows = {t["name"]: t for t in man["tensors"]}
        binf = open(sb_p, "rb", 0)
        import mmap
        sb = mmap.mmap(binf.fileno(), 0, access=mmap.ACCESS_READ)
        pos = json.load(open(pos_p))
        pool = bf16(np.fromfile(pool_p, dtype=np.uint16))
    except OSError as e:
        print(f"RED: missing dump ({e}) — the append has not produced bytes yet")
        return 1

    def w8g32_row(name, r):
        t = rows[name]; base = t["offset"]
        C = t["ne"][0]
        codes = np.frombuffer(sb[base + r * C: base + (r + 1) * C], dtype=np.uint8).astype(np.float32) - 128.0
        gs = C // 160
        sc = np.frombuffer(sb[base + t["bytes"] - 320 + r * 320: base + t["bytes"] - 320 + (r + 1) * 320], dtype=np.float16).astype(np.float32)
        return (codes.reshape(160, gs) * sc[:, None]).reshape(C)

    Tc = fused.shape[1]
    max_dev = 0.0
    for l in range(5):
        blk = f"blk.{l}."
        wk = np.stack([w8g32_row(blk + "attn_k.weight", r) for r in range(1024)])
        wv = np.stack([w8g32_row(blk + "attn_v.weight", r) for r in range(1024)])
        kn = bf16(np.asarray(rows[blk + "attn_k_norm.weight"]["_cpu"]))
        for c in range(min(Tc, len(pos))):
            k_raw = wk @ fused[:, c]
            v     = wv @ fused[:, c]
            kh = k_raw.reshape(8, 128)
            kh = kh / np.sqrt((kh ** 2).mean(axis=1, keepdims=True) + 1e-6) * kn.reshape(1, -1)
            rot = 128
            idx = np.arange(rot // 2)
            inv = (1e7 ** (-2 * idx / rot)).astype(np.float32)
            for h in range(8):
                x, y = kh[h, :rot // 2].copy(), kh[h, rot // 2:].copy()
                kh[h, :rot // 2] = x * inv - y * inv
                kh[h, rot // 2:] = x * inv + y * inv
            print(f"block {l} col {c}: k_ctx[:4]={kh.reshape(-1)[:4]}  v[:4]={v[:4]}")
    print("RED-ANALYSIS complete — compare these against the POOLDUMP bytes; the device fn is not wired yet")
    return 1

if __name__ == "__main__":
    sys.exit(main())
