#!/usr/bin/env python3
import argparse, json, os, re, shlex, subprocess, sys, tempfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("unit")
    ap.add_argument("--build", default="build-flash-hip72")
    ap.add_argument("--fail-on-scratch", action="store_true")
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    a.extra = extra
    unit = os.path.realpath(a.unit)
    cc = json.load(open(os.path.join(a.build, "compile_commands.json")))
    ent = [e for e in cc if os.path.realpath(os.path.join(e.get("directory", "."), e["file"])) == unit]
    if not ent:
        sys.exit(f"{a.unit}: no entry in {a.build}/compile_commands.json (is it a source of the project?)")
    args = shlex.split(ent[0]["command"])
    out = []
    skip = False
    for t in args:
        if skip:
            skip = False
            continue
        if t == "-o":
            skip = True
            continue
        if t == "-c" or os.path.realpath(os.path.join(ent[0]["directory"], t)) == unit:
            continue
        out.append(t)
    with tempfile.TemporaryDirectory() as td:
        s = os.path.join(td, "unit.s")
        cmd = ["nice", "-n", "10"] + out + a.extra + ["-S", "--cuda-device-only", "-o", s, unit]
        r = subprocess.run(cmd, cwd=ent[0]["directory"], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(s):
            sys.exit("compile failed:\n" + r.stderr[-2000:])
        txt = open(s).read()
    rows = []
    for b in re.finditer(r"\.group_segment_fixed_size:\s+(\d+).*?\.name:\s+(\S+).*?\.private_segment_fixed_size:\s+(\d+).*?\.sgpr_count:\s+(\d+).*?\.vgpr_count:\s+(\d+)", txt, re.S):
        lds, name, scratch, sgpr, vgpr = b.groups()
        rows.append((name, int(vgpr), int(scratch), int(lds)))
    if not rows:
        sys.exit("no kernel metadata found in the assembly")
    bad = 0
    print(f"{'kernel':100s} {'VGPR':>5s} {'scratch B/lane':>15s} {'LDS B':>7s}")
    for name, v, sc, lds in rows:
        print(f"{name[:100]:100s} {v:5d} {sc:15d} {lds:7d}" + ("   <-- SPILLS" if sc else ""))
        bad += sc > 0
    if bad and a.fail_on_scratch:
        sys.exit(1)


if __name__ == "__main__":
    main()
