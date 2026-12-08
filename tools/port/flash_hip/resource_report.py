#!/usr/bin/env python3
import argparse, csv, json, os, re, shlex, statistics, subprocess, sys

UNITS = {
    "kernels": "gen/impl/kernels.cu",
    "native_mmvq": "gen/cuda/native_mmvq.cu",
    "iq_kernels": "gen/cuda/iq_kernels.cu",
}
FIELDS = [("SGPRs", "sgprs"), ("VGPRs", "vgprs"), ("ScratchSize [bytes/lane]", "scratch"), ("Occupancy [waves/SIMD]", "occupancy"),
          ("SGPRs Spill", "sgpr_spill"), ("VGPRs Spill", "vgpr_spill"), ("LDS Size [bytes/block]", "lds")]
REMARK = re.compile(r"remark:\s+(Function Name:\s+(\S+)|([A-Za-z \[\]/]+?):\s+(\S+))\s+\[-Rpass-analysis=kernel-resource-usage\]")
BREAK = False


def short_name(d):
    d = d.strip()
    d = d.replace("(anonymous namespace)::", "")
    if d.endswith(")"):
        depth = 0
        for i in range(len(d) - 1, -1, -1):
            if d[i] == ")":
                depth += 1
            elif d[i] == "(":
                depth -= 1
                if depth == 0:
                    d = d[:i]
                    break
    d = re.sub(r"^(?:void|unsigned int|int|float)\s+", "", d)
    for ns in ("slgguf::kernels::", "starlight::flash_next::k::", "starlight::flash_next::"):
        d = d.replace(ns, "")
    return d


def demangle(names):
    try:
        out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, timeout=60).stdout.split("\n")
    except Exception:
        return list(names)
    return [short_name(d) or n for n, d in zip(names, out)]


def parse(text, unit):
    blocks, cur = [], None
    for line in text.splitlines():
        m = REMARK.search(line)
        if not m:
            continue
        if m.group(2):
            if cur is not None:
                blocks.append(cur)
            cur = {"unit": unit, "mangled": m.group(2)}
            continue
        key, val = m.group(3).strip(), m.group(4)
        if cur is None:
            continue
        for label, name in FIELDS:
            if key == label:
                if BREAK:
                    val = "0"
                cur[name] = int(val)
    if cur is not None:
        blocks.append(cur)
    kernels, devfns = [], []
    for r in blocks:
        missing = [n for _, n in FIELDS if n not in r]
        if not missing:
            kernels.append(r)
        elif missing == ["lds"] and r.get("vgprs") == 0 and r.get("occupancy") == 0:
            devfns.append(r)
        else:
            raise SystemExit(f"resource_report: {r['mangled']} in {unit}: field(s) {missing} missing from the remarks and it is not an all-zero "
                             f"device function (clang output format changed?)")
    return kernels, devfns


def check_isa_count(unit, n_kernels, n_directives):
    if n_kernels != n_directives:
        raise SystemExit(f"resource_report: {unit}: {n_kernels} kernels parsed from the remarks but the ISA defines {n_directives} (.amdhsa_kernel) "
                         f"-- the report does not account for every entry point")


def summarise(rows, devfn_counts=None):
    devfn_counts = devfn_counts or {}
    out = []
    for unit in UNITS:
        rs = [r for r in rows if r["unit"] == unit]
        if not rs:
            out.append(f"### {unit}\n\nNO KERNELS PARSED -- the report is invalid for this unit.\n")
            continue
        v = [r["vgprs"] for r in rs]
        spill = [r for r in rs if r["vgpr_spill"] > 0 or r["sgpr_spill"] > 0]
        scr = [r for r in rs if r["scratch"] > 0]
        low = [r for r in rs if r["occupancy"] < 8]
        out.append(f"### {unit}\n")
        out.append(f"{len(rs)} kernels (entry points, cross-checked against the ISA's `.amdhsa_kernel` count) and {devfn_counts.get(unit, 0)} non-inlined "
                   f"`__device__` functions (no launchable entry; not rows below); VGPRs max {max(v)}, median {int(statistics.median(v))}; LDS max {max(r['lds'] for r in rs)} B/block; "
                   f"occupancy min {min(r['occupancy'] for r in rs)} waves/SIMD; **VGPR/SGPR spills: {len(spill)}**, **scratch > 0: {len(scr)}**, "
                   f"occupancy < 8: {len(low)}.\n")
        out.append("| kernel | VGPRs | SGPRs | scratch B/lane | spill v/s | LDS B | occupancy |\n|---|---|---|---|---|---|---|")
        key = sorted(rs, key=lambda r: (-(r["vgpr_spill"] + r["sgpr_spill"] + r["scratch"]), -r["vgprs"]))[:14]
        for r in key:
            out.append(f"| `{r['kernel'][:90]}` | {r['vgprs']} | {r['sgprs']} | {r['scratch']} | {r['vgpr_spill']}/{r['sgpr_spill']} | {r['lds']} | {r['occupancy']} |")
        out.append("")
    return "\n".join(out)


FIXTURE = """\
k.cu:1:1: remark: Function Name: _Z3fooPf [-Rpass-analysis=kernel-resource-usage]
k.cu:1:1: remark:     SGPRs: 24 [-Rpass-analysis=kernel-resource-usage]
k.cu:1:1: remark:     VGPRs: 190 [-Rpass-analysis=kernel-resource-usage]
k.cu:1:1: remark:     ScratchSize [bytes/lane]: 64 [-Rpass-analysis=kernel-resource-usage]
k.cu:1:1: remark:     Dynamic Stack: False [-Rpass-analysis=kernel-resource-usage]
k.cu:1:1: remark:     Occupancy [waves/SIMD]: 8 [-Rpass-analysis=kernel-resource-usage]
k.cu:1:1: remark:     SGPRs Spill: 0 [-Rpass-analysis=kernel-resource-usage]
k.cu:1:1: remark:     VGPRs Spill: 12 [-Rpass-analysis=kernel-resource-usage]
k.cu:1:1: remark:     LDS Size [bytes/block]: 4096 [-Rpass-analysis=kernel-resource-usage]
k.cu:9:1: remark: Function Name: _Z3barPf [-Rpass-analysis=kernel-resource-usage]
k.cu:9:1: remark:     SGPRs: 8 [-Rpass-analysis=kernel-resource-usage]
k.cu:9:1: remark:     VGPRs: 16 [-Rpass-analysis=kernel-resource-usage]
k.cu:9:1: remark:     ScratchSize [bytes/lane]: 0 [-Rpass-analysis=kernel-resource-usage]
k.cu:9:1: remark:     Dynamic Stack: False [-Rpass-analysis=kernel-resource-usage]
k.cu:9:1: remark:     Occupancy [waves/SIMD]: 16 [-Rpass-analysis=kernel-resource-usage]
k.cu:9:1: remark:     SGPRs Spill: 0 [-Rpass-analysis=kernel-resource-usage]
k.cu:9:1: remark:     VGPRs Spill: 0 [-Rpass-analysis=kernel-resource-usage]
k.cu:9:1: remark:     LDS Size [bytes/block]: 0 [-Rpass-analysis=kernel-resource-usage]
"""


DEVFN = """\
k.cu:20:1: remark: Function Name: _Z6helperv [-Rpass-analysis=kernel-resource-usage]
k.cu:20:1: remark:     SGPRs: 0 [-Rpass-analysis=kernel-resource-usage]
k.cu:20:1: remark:     VGPRs: 0 [-Rpass-analysis=kernel-resource-usage]
k.cu:20:1: remark:     ScratchSize [bytes/lane]: 0 [-Rpass-analysis=kernel-resource-usage]
k.cu:20:1: remark:     Dynamic Stack: False [-Rpass-analysis=kernel-resource-usage]
k.cu:20:1: remark:     Occupancy [waves/SIMD]: 0 [-Rpass-analysis=kernel-resource-usage]
k.cu:20:1: remark:     SGPRs Spill: 0 [-Rpass-analysis=kernel-resource-usage]
k.cu:20:1: remark:     VGPRs Spill: 0 [-Rpass-analysis=kernel-resource-usage]
"""


def selftest():
    fails = []

    def chk(name, ok):
        print(("  PASS  " if ok else "  FAIL  ") + name)
        if not ok:
            fails.append(name)

    def raises(fn):
        try:
            fn()
        except SystemExit:
            return True
        return False

    rows, dev = parse(FIXTURE, "kernels")
    chk("two kernels parsed from the fixture, no device functions", len(rows) == 2 and not dev)
    a = rows[0]
    chk("a spilling kernel is reported as spilling (VGPR 190, spill 12, scratch 64, LDS 4096, occupancy 8)",
        (a["vgprs"], a["vgpr_spill"], a["scratch"], a["lds"], a["occupancy"]) == (190, 12, 64, 4096, 8))
    b = rows[1]
    chk("a clean kernel is reported clean", (b["vgprs"], b["vgpr_spill"], b["scratch"], b["occupancy"]) == (16, 0, 0, 16))
    chk("a kernel with a missing field is an ERROR, not a short row", raises(lambda: parse(FIXTURE.replace("VGPRs Spill: 12", "VGPRs Spill-XX: 12"), "kernels")))
    rows2, dev2 = parse(FIXTURE + DEVFN, "kernels")
    chk("an all-zero block without an LDS line is a device function, not a kernel", len(rows2) == 2 and len(dev2) == 1)
    chk("a block without LDS but with nonzero registers is an ERROR (not mistaken for a device function)",
        raises(lambda: parse(FIXTURE.replace("    LDS Size [bytes/block]: 4096 [-Rpass-analysis=kernel-resource-usage]\n", ""), "kernels")))
    chk("ISA count equal to the kernel count passes", not raises(lambda: check_isa_count("kernels", 2, 2)))
    chk("ISA count different from the kernel count is an ERROR", raises(lambda: check_isa_count("kernels", 2, 3)))
    md = summarise([dict(r, kernel=r["mangled"]) for r in rows], {"kernels": 1})
    chk("the summary counts exactly one spiller", "**VGPR/SGPR spills: 1**" in md)
    chk("the summary reports the device-function count", "and 1 non-inlined" in md)
    chk("a unit with no kernels says so loudly", "NO KERNELS PARSED" in md)
    chk("short_name keeps the template args and drops the parameter list (anonymous namespace + (ggml_type)16 inside the args)",
        short_name("void slgguf::kernels::(anonymous namespace)::native_mmvq<(ggml_type)16, 4>(block_q8_1 const*, float*, int)")
        == "native_mmvq<(ggml_type)16, 4>")
    chk("short_name on a plain glue kernel", short_name("starlight::flash_next::k::(anonymous namespace)::grouped_rmsnorm_k(float const*, float*, int, int, float)") == "grouped_rmsnorm_k")
    print(f"result: {'all cells passed' if not fails else str(len(fails)) + ' failed'}")
    return 1 if fails else 0


def main():
    global BREAK
    ap = argparse.ArgumentParser()
    ap.add_argument("--build")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--falsify", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        BREAK = a.falsify
        sys.exit(selftest())
    if not a.build or not a.out:
        ap.error("--build and --out are required")
    cc = json.load(open(os.path.join(a.build, "compile_commands.json")))
    os.makedirs(a.out, exist_ok=True)
    rows, devfn_counts = [], {}
    for unit, suffix in UNITS.items():
        ent = [e for e in cc if e["file"].endswith(suffix)]
        if len(ent) != 1:
            sys.exit(f"resource_report: expected exactly one compile command for {suffix}, found {len(ent)}")
        toks = shlex.split(ent[0].get("command") or " ".join(ent[0]["arguments"]))
        cmd, skip = [], False
        for t in toks:
            if skip:
                skip = False
                continue
            if t == "-o":
                skip = True
                continue
            if t == "-c":
                continue
            cmd.append(t)
        isa = os.path.abspath(os.path.join(a.out, f".{unit}.s.tmp"))
        cmd += ["--cuda-device-only", "-S", "-o", isa, "-Rpass-analysis=kernel-resource-usage"]
        print(f"[{unit}] compiling (device only) ...", flush=True)
        p = subprocess.run(["nice", "-n", "19", "systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=6G", "-p", "MemorySwapMax=0"] + cmd,
                           cwd=ent[0]["directory"], capture_output=True, text=True)
        text = p.stderr
        open(os.path.join(a.out, f"raw_{unit}.txt"), "w").write(text)
        errs = len(re.findall(r"\berror:", text))
        if p.returncode != 0 or errs:
            sys.exit(f"resource_report: {unit}: compile failed (rc={p.returncode}, {errs} errors) -- see raw_{unit}.txt")
        rs, dev = parse(text, unit)
        n_dir = sum(1 for ln in open(isa, errors="replace") if ln.lstrip().startswith(".amdhsa_kernel "))
        os.remove(isa)
        if not rs:
            sys.exit(f"resource_report: {unit}: zero kernels parsed -- refusing to write an empty report")
        check_isa_count(unit, len(rs), n_dir)
        rows += rs
        devfn_counts[unit] = len(dev)
        print(f"[{unit}] {len(rs)} kernels (= {n_dir} .amdhsa_kernel in the ISA), {len(dev)} device functions", flush=True)
    names = demangle([r["mangled"] for r in rows])
    for r, n in zip(rows, names):
        r["kernel"] = n
    with open(os.path.join(a.out, "kernel_resources.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit", "kernel", "mangled"] + [n for _, n in FIELDS])
        for r in rows:
            w.writerow([r["unit"], r["kernel"], r["mangled"]] + [r[n] for _, n in FIELDS])
    head = "# B2 kernel resource report (gfx1201, -O3, -ffp-contract=off)\n\nGenerated by tools/port/flash_hip/resource_report.py from the patched units CMake builds. " \
           "Spills and scratch are performance watchlists, not correctness gates.\n\n"
    open(os.path.join(a.out, "REPORT.md"), "w").write(head + summarise(rows, devfn_counts) + "\n")
    print(open(os.path.join(a.out, "REPORT.md")).read())


if __name__ == "__main__":
    main()
