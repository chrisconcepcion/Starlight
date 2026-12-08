#!/usr/bin/env python3
import numpy as np

from ggml_iq_tables import IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_IQ4NL

_F32 = np.float32
_IQ2S = np.array(IQ2S_GRID, dtype=np.uint64)
_IQ3S = np.array(IQ3S_GRID, dtype=np.uint32)
_IQ3XXS = np.array(IQ3XXS_GRID, dtype=np.uint32)
_KSIGNS = np.array(KSIGNS_IQ2XS, dtype=np.uint8)
_KMASK = np.array(KMASK_IQ2XS, dtype=np.uint8)
_KVALUES = np.array(KVALUES_IQ4NL, dtype=np.float32)


def _half(b):
    return np.ascontiguousarray(b).view("<f2").reshape(-1).astype(_F32)


def _grid_bytes(grid, width):
    g = grid.astype(np.uint64)
    shifts = (np.arange(width, dtype=np.uint64) * np.uint64(8))
    return ((g[..., None] >> shifts) & np.uint64(0xFF)).astype(_F32)


def _sign_mul(signs_byte, count):
    bits = (signs_byte[..., None] & _KMASK[:count]) != 0
    return np.where(bits, _F32(-1.0), _F32(1.0))


def dq_q8_0(blocks):
    d = _half(blocks[:, 0:2])
    qs = blocks[:, 2:34].view(np.int8).astype(_F32)
    return d[:, None] * qs


def dq_iq4_nl(blocks):
    d = _half(blocks[:, 0:2])
    qs = blocks[:, 2:18]
    lo = _KVALUES[qs & 0xF]
    hi = _KVALUES[qs >> 4]
    return d[:, None] * np.concatenate([lo, hi], axis=1)


def dq_iq4_xs(blocks):
    n = blocks.shape[0]
    d = _half(blocks[:, 0:2])
    scales_h = blocks[:, 2:4].copy().view("<u2").reshape(-1).astype(np.uint32)
    scales_l = blocks[:, 4:8]
    qs = blocks[:, 8:136]
    out = np.empty((n, 256), _F32)
    for ib in range(8):
        ls = ((scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0xF).astype(np.int32) | (
            ((scales_h >> (2 * ib)) & 3).astype(np.int32) << 4)
        dl = d * (ls - 32).astype(_F32)
        q = qs[:, 16 * ib:16 * ib + 16]
        out[:, 32 * ib:32 * ib + 16] = dl[:, None] * _KVALUES[q & 0xF]
        out[:, 32 * ib + 16:32 * ib + 32] = dl[:, None] * _KVALUES[q >> 4]
    return out


def dq_iq3_xxs(blocks):
    n = blocks.shape[0]
    d = _half(blocks[:, 0:2])
    qs_all = blocks[:, 2:98]
    out = np.empty((n, 256), _F32)
    for ib32 in range(8):
        qs = qs_all[:, 8 * ib32:8 * ib32 + 8]
        aux32 = np.ascontiguousarray(qs_all[:, 64 + 4 * ib32:64 + 4 * ib32 + 4]).view("<u4").reshape(-1).astype(np.uint32)
        db = d * (_F32(0.5) + (aux32 >> 28).astype(_F32)) * _F32(0.5)
        for l in range(4):
            signs = _KSIGNS[(aux32 >> (7 * l)) & 127]
            g1 = _grid_bytes(_IQ3XXS[qs[:, 2 * l]], 4)
            g2 = _grid_bytes(_IQ3XXS[qs[:, 2 * l + 1]], 4)
            s1 = _sign_mul(signs, 8)
            base = 32 * ib32 + 8 * l
            out[:, base:base + 4] = db[:, None] * g1 * s1[:, 0:4]
            out[:, base + 4:base + 8] = db[:, None] * g2 * s1[:, 4:8]
    return out


def dq_iq3_s(blocks):
    n = blocks.shape[0]
    d = _half(blocks[:, 0:2])
    qs_all = blocks[:, 2:66]
    qh_all = blocks[:, 66:74]
    signs_all = blocks[:, 74:106]
    scales = blocks[:, 106:110]
    out = np.empty((n, 256), _F32)
    for pair in range(4):
        sc = scales[:, pair]
        dbs = (d * (1 + 2 * (sc & 0xF)).astype(_F32), d * (1 + 2 * (sc >> 4)).astype(_F32))
        for half in range(2):
            ib32 = 2 * pair + half
            qs = qs_all[:, 16 * pair + 8 * half:16 * pair + 8 * half + 8].astype(np.int32)
            qh = qh_all[:, 2 * pair + half].astype(np.int32)
            sg = signs_all[:, 8 * pair + 4 * half:8 * pair + 4 * half + 4]
            for l in range(4):
                i1 = qs[:, 2 * l] | ((qh << (8 - 2 * l)) & 256)
                i2 = qs[:, 2 * l + 1] | ((qh << (7 - 2 * l)) & 256)
                g1 = _grid_bytes(_IQ3S[i1], 4)
                g2 = _grid_bytes(_IQ3S[i2], 4)
                s = _sign_mul(sg[:, l], 8)
                base = 32 * ib32 + 8 * l
                out[:, base:base + 4] = dbs[half][:, None] * g1 * s[:, 0:4]
                out[:, base + 4:base + 8] = dbs[half][:, None] * g2 * s[:, 4:8]
    return out


def dq_iq2_s(blocks):
    n = blocks.shape[0]
    d = _half(blocks[:, 0:2])
    qs_all = blocks[:, 2:66]
    qh = blocks[:, 66:74]
    scales = blocks[:, 74:82]
    out = np.empty((n, 256), _F32)
    for ib32 in range(8):
        sc = scales[:, ib32]
        db = (d * (_F32(0.5) + (sc & 0xF).astype(_F32)) * _F32(0.25), d * (_F32(0.5) + (sc >> 4).astype(_F32)) * _F32(0.25))
        qs = qs_all[:, 4 * ib32:4 * ib32 + 4].astype(np.int32)
        signs = qs_all[:, 32 + 4 * ib32:32 + 4 * ib32 + 4]
        qhv = qh[:, ib32].astype(np.int32)
        for l in range(4):
            idx = qs[:, l] | ((qhv << (8 - 2 * l)) & 0x300)
            g = _grid_bytes(_IQ2S[idx], 8)
            s = _sign_mul(signs[:, l], 8)
            base = 32 * ib32 + 8 * l
            out[:, base:base + 8] = db[l // 2][:, None] * g * s
    return out


def _scale_min_k4(j, scales):
    if j < 4:
        sc = scales[:, j] & 63
        m = scales[:, j + 4] & 63
    else:
        sc = (scales[:, j + 4] & 0xF) | ((scales[:, j - 4] >> 6) << 4)
        m = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    return sc.astype(_F32), m.astype(_F32)


def dq_q4_k(blocks):
    n = blocks.shape[0]
    d = _half(blocks[:, 0:2])
    dmin = _half(blocks[:, 2:4])
    scales = blocks[:, 4:16]
    qs_all = blocks[:, 16:144]
    out = np.empty((n, 256), _F32)
    for chunk in range(4):
        sc1, m1 = _scale_min_k4(2 * chunk, scales)
        sc2, m2 = _scale_min_k4(2 * chunk + 1, scales)
        d1, mm1 = d * sc1, dmin * m1
        d2, mm2 = d * sc2, dmin * m2
        q = qs_all[:, 32 * chunk:32 * chunk + 32]
        out[:, 64 * chunk:64 * chunk + 32] = d1[:, None] * (q & 0xF).astype(_F32) - mm1[:, None]
        out[:, 64 * chunk + 32:64 * chunk + 64] = d2[:, None] * (q >> 4).astype(_F32) - mm2[:, None]
    return out


def dq_q5_k(blocks):
    n = blocks.shape[0]
    d = _half(blocks[:, 0:2])
    dmin = _half(blocks[:, 2:4])
    scales = blocks[:, 4:16]
    qh = blocks[:, 16:48]
    qs_all = blocks[:, 48:176]
    out = np.empty((n, 256), _F32)
    for chunk in range(4):
        sc1, m1 = _scale_min_k4(2 * chunk, scales)
        sc2, m2 = _scale_min_k4(2 * chunk + 1, scales)
        d1, mm1 = d * sc1, dmin * m1
        d2, mm2 = d * sc2, dmin * m2
        u1 = np.uint8(1 << (2 * chunk))
        u2 = np.uint8(2 << (2 * chunk))
        ql = qs_all[:, 32 * chunk:32 * chunk + 32]
        hi1 = np.where((qh & u1) != 0, 16, 0).astype(np.int32)
        hi2 = np.where((qh & u2) != 0, 16, 0).astype(np.int32)
        out[:, 64 * chunk:64 * chunk + 32] = d1[:, None] * ((ql & 0xF).astype(np.int32) + hi1).astype(_F32) - mm1[:, None]
        out[:, 64 * chunk + 32:64 * chunk + 64] = d2[:, None] * ((ql >> 4).astype(np.int32) + hi2).astype(_F32) - mm2[:, None]
    return out


def dq_q6_k(blocks):
    n = blocks.shape[0]
    ql_all = blocks[:, 0:128]
    qh_all = blocks[:, 128:192]
    sc_all = blocks[:, 192:208].view(np.int8)
    d = _half(blocks[:, 208:210])
    out = np.empty((n, 256), _F32)
    for half in range(2):
        ql = ql_all[:, 64 * half:64 * half + 64].astype(np.int32)
        qh = qh_all[:, 32 * half:32 * half + 32].astype(np.int32)
        sc = sc_all[:, 8 * half:8 * half + 8].astype(_F32)
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[:, l] & 0xF) | (((qh[:, l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[:, l + 32] & 0xF) | (((qh[:, l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[:, l] >> 4) | (((qh[:, l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[:, l + 32] >> 4) | (((qh[:, l] >> 6) & 3) << 4)) - 32
            base = 128 * half + l
            out[:, base + 0] = d * sc[:, is_ + 0] * q1.astype(_F32)
            out[:, base + 32] = d * sc[:, is_ + 2] * q2.astype(_F32)
            out[:, base + 64] = d * sc[:, is_ + 4] * q3.astype(_F32)
            out[:, base + 96] = d * sc[:, is_ + 6] * q4.astype(_F32)
    return out


def dq_q2_0(blocks):
    d = _half(blocks[:, 0:2])
    qs = blocks[:, 2:18]
    shifts = np.arange(4, dtype=np.uint8) * 2
    codes = ((qs[:, :, None] >> shifts) & 3).reshape(blocks.shape[0], 64).astype(_F32)
    return d[:, None] * (codes - _F32(1.0))


def dq_bf16(blocks):
    u = np.ascontiguousarray(blocks).view("<u2").reshape(blocks.shape[0], -1).astype(np.uint32) << 16
    return u.view(np.float32)


def dq_f16(blocks):
    return np.ascontiguousarray(blocks).view("<f2").reshape(blocks.shape[0], -1).astype(_F32)


def dq_f32(blocks):
    return np.ascontiguousarray(blocks).view("<f4").reshape(blocks.shape[0], -1).copy()


DECODERS = {
    "Q8_0": (dq_q8_0, 32, 34),
    "Q4_K": (dq_q4_k, 256, 144),
    "Q5_K": (dq_q5_k, 256, 176),
    "Q6_K": (dq_q6_k, 256, 210),
    "IQ4_NL": (dq_iq4_nl, 32, 18),
    "IQ4_XS": (dq_iq4_xs, 256, 136),
    "IQ3_XXS": (dq_iq3_xxs, 256, 98),
    "IQ3_S": (dq_iq3_s, 256, 110),
    "IQ2_S": (dq_iq2_s, 256, 82),
    "Q2_0": (dq_q2_0, 64, 18),
    "BF16": (dq_bf16, 1, 2),
    "F16": (dq_f16, 1, 2),
    "F32": (dq_f32, 1, 4),
}


def dequantize(type_name, raw, n_elements):
    fn, el, by = DECODERS[type_name]
    if n_elements % el or len(raw) != n_elements // el * by:
        raise ValueError("%s: %d bytes is not %d elements" % (type_name, len(raw), n_elements))
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_elements // el, by)
    return fn(blocks).reshape(-1)
