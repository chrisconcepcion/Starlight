import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_ref as br

C, T, G, K, GS, P = 4, 3, 2, 2, 2, 3
base = [float(((c * K + k) * 2 + s + 1)) for c in range(C) for k in range(K) for s in range(2)]
proj = [float((s + 1) * 10 + (k + 1) * 3 + g + tok)
        for s in range(2) for k in range(K) for g in range(G) for tok in range(T)]
x = [float(c * T + tok + 1) for c in range(C) for tok in range(T)]
out = br.grouped_dynamic_depthwise_conv(
    [x[c * T:(c + 1) * T] for c in range(C)],
    [[[base[(c * K + k) * 2 + s] for s in range(2)] for k in range(K)] for c in range(C)],
    [[proj[(s * (K * G) + k * G + g) * T + tok] for tok in range(T)]
     for s in range(2) for k in range(K) for g in range(G)],
    GS, K, 0, P)
flat = [v for col in out for v in col]
sys.stdout.buffer.write(struct.pack("<%dd" % len(flat), *flat))
