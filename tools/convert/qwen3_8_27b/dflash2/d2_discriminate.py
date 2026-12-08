#!/usr/bin/env python3
import re
import sys

pack_re = re.compile(r"\[PACK\] rank=(\d+) step=(\d+) j=(\d+) b=(\d+) ext=(\d+) d=\[(-?\d+) (-?\d+) (-?\d+)\]")
lic_re = re.compile(r"\[LICDBG\] step=(\d+) j=(\d+) b=(\d+) acc=(\d+) lic=\[(-?\d+) (-?\d+) (-?\d+) (-?\d+)\]")

packs, lics = {}, {}
for line in open(sys.argv[1] if len(sys.argv) > 1 else "/dev/stdin"):
    m = pack_re.search(line)
    if m and m.group(1) == "0":
        packs[(int(m.group(2)), int(m.group(4)))] = [int(m.group(i)) for i in (6, 7, 8)]
    m = lic_re.search(line)
    if m and m.group(1) == "0":
        lics[(int(m.group(2)), int(m.group(3)))] = [int(m.group(i)) for i in (5, 6, 7, 8)]

keys = sorted(set(packs) & set(lics))
if not keys:
    print("no matching PACK/LICDBG pairs found (rank 0)")
    sys.exit(0)
d1_hit = 0
for step, b in keys:
    d = packs[(step, b)]
    lic = lics[(step, b)]
    hit = d[0] == lic[0]
    d1_hit += hit
    near = d[0] in lic
    print(f"step={step:2d} lane={b} ext-- d1={d[0]:>7d} lic0={lic[0]:>7d} "
          f"{'MATCH' if hit else 'MISS'}{' (in lic window)' if near else ''}  "
          f"d=[{d[0]},{d[1]},{d[2]}] lic=[{lic[0]},{lic[1]},{lic[2]},{lic[3]}] acc={lic[4] if len(lic)>4 else ''}")
print(f"\nd1==lic0 agreement: {d1_hit}/{len(keys)} rounds")
