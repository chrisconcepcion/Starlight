import struct
import sys

from gguf_reader import read_inventory

def w4g64_f16s_bytes(n_elements: int) -> int:
    groups = (n_elements + 63) // 64
    return groups * 34


def nvfp4_bytes(n_elements: int) -> int:
    blocks = (n_elements + 15) // 16
    return blocks * 9


def encoded_bytes(kind: str, n_elements: int) -> int:
    if kind in ("Q4_K", "Q5_K", "Q6_K", "Q8_0"):
        return w4g64_f16s_bytes(n_elements), nvfp4_bytes(n_elements)
    if kind in ("F16", "BF16", "F32"):
        return n_elements * 2, n_elements * 2
    raise ValueError(f"unhandled ggml kind {kind}")


def main() -> int:
    path = sys.argv[1]
    inv = read_inventory(path)
    rows = []
    total_source = 0
    total_w4 = 0
    total_nv4 = 0
    for tensor in inv.tensors:
        n = tensor.n_elements
        source = tensor.data_bytes
        w4, nv4 = encoded_bytes(tensor.type_name, n)
        total_source += source
        total_w4 += w4
        total_nv4 += nv4
        rows.append((tensor.name, tensor.type_name, n, source, w4, nv4))
    rows.sort(key=lambda r: -r[4])
    print(f"{'tensor':44s} {'kind':6s} {'elements':>12s} {'source':>12s} {'W4G64':>12s} {'NVFP4':>12s}")
    for name, kind, n, src, w4, nv4 in rows[:12]:
        print(f"{name:44s} {kind:6s} {n:12,d} {src:12,d} {w4:12,d} {nv4:12,d}")
    hidden_w4 = sum(r[4] for r in rows[12:])
    hidden_nv = sum(r[5] for r in rows[12:])
    print(f"{'  ... ' + str(len(rows) - 12) + ' more tensors':44s} {'':6s} {'':>12s} {'':>12s} {hidden_w4:12,d} {hidden_nv:12,d}")
    print(f"\nTOTAL source (Q4_K_M artifact): {total_source:,.0f} B = {total_source / 2**20:,.1f} MiB")
    print(f"TOTAL W4G64_F16S:               {total_w4:,.0f} B = {total_w4 / 2**20:,.1f} MiB")
    print(f"TOTAL NVFP4:                    {total_nv4:,.0f} B = {total_nv4 / 2**20:,.1f} MiB")
    print(f"delta vs borrowed 1134 MiB: W4G64 {total_w4 / 2**20 - 1134:+,.1f} | NVFP4 {total_nv4 / 2**20 - 1134:+,.1f}")
    for label, fixed_old in (("k5v4@163,840", 16358),):
        for wname, wtot in (("W4G64", total_w4), ("NVFP4", total_nv4)):
            new = fixed_old - 1134 + wtot / 2**20
            print(f"ladder cell {label} [{wname} weights]: {new:,.0f} MiB vs 16310 -> "
                  f"{'FITS' if new <= 16310 else 'OVER'}, slack {16310 - new:+,.0f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
