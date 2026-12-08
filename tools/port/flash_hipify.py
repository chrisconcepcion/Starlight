#!/usr/bin/env python3
import argparse, hashlib, json, os, re, shutil, sys, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DIRS = {
    "cuda": os.path.join(ROOT, "src", "kernels", "gguf", "cuda"),
    "impl": os.path.join(ROOT, "src", "targets", "qwen3_8_flash_next", "impl"),
}
COPY_ALL = {"cuda"}
SHADOWED = [
    ("src/kernels/gguf/include/slgguf/kernels/dp4a.hpp", "src/common/hip_shim_gfx1201/slgguf/kernels/dp4a.hpp"),
    ("src/kernels/gguf/include/slgguf/kernels/pdl.hpp", "src/common/hip_shim_gfx1201/slgguf/kernels/pdl.hpp"),
]
PIN = os.path.join(ROOT, "src", "common", "hip_shim_gfx1201", "SHADOWS.sha256")

LAUNCH_DEPENDENT_OLD = """    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = s;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    (void) cudaLaunchKernelEx(&cfg, kernel, args...);
"""
LAUNCH_DEPENDENT_NEW = """    // HIP: no programmatic stream serialization; the dependent kernel is the plain launch (pdl_wait() is a no-op there)
    kernel<<<grid, dim3(256), 0, s>>>(args...);
"""
VRAM_LAUNCH_OLD = """    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned) blocks);
    cfg.blockDim = dim3(kDmThreads);
    cfg.stream = (cudaStream_t) stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeCooperative;
    at[0].val.cooperative = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, plan, xq, L, gate, up, out, sync);
"""
VRAM_LAUNCH_NEW = """    // HIP: no cudaLaunchKernelEx; a cooperative launch is hipLaunchCooperativeKernel with an array of argument pointers
    // (order = the kernel's parameter list).  The grid must be co-resident: the down items wait on other blocks' items.
    void* params[] = {(void*) &plan, (void*) &xq, (void*) &L, (void*) &gate, (void*) &up, (void*) &out, (void*) &sync};
    const cudaError_t e = cudaLaunchCooperativeKernel((const void*) kernel, dim3((unsigned) blocks), dim3(kDmThreads),
                                                      params, 0, (cudaStream_t) stream);
"""
PRMT_OLD = '    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(r) : "r"(x));\n'
PRMT_NEW = ("    // prmt selector 0xba98 = bytes 0..3 of x, each with the sign-replicate bit: a byte becomes 0xff if its top bit is set, else 0\n"
            "    r = ((x >> 7) & 0x01010101u) * 0xffu;\n")
TMA_TRAP = "__builtin_trap();   // HIP: no TMA bulk copy / mbarrier (the TMA kernel is refused on the host: P13)"
TMA_BLOCKS = [
    ('    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(dm_smem(bar)), "r"(bytes) : "memory");\n',
     "    " + TMA_TRAP + "\n"),
    ('    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n'
     '                 :: "r"(dm_smem(dst)), "l"(src), "r"(bytes), "r"(dm_smem(bar)) : "memory");\n',
     "    (void) dst; (void) src; (void) bytes; (void) bar;\n"),
    ('        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"\n'
     '                     : "=r"(ok) : "r"(dm_smem(bar)), "r"(parity) : "memory");\n',
     "        (void) parity; " + TMA_TRAP + "\n"),
    ('            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(dm_smem(&sm.bar[i])) : "memory");\n',
     "            (void) i; " + TMA_TRAP + "\n"),
    ('        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n',
     "        (void) sm;\n"),
]
TMA_REFUSE_OLD = "    if (kind == 1) {\n        if (L.gu_row * kTmaGuRows > (size_t) kTmaStage ||"
TMA_REFUSE_NEW = ('    if (kind == 1) {\n'
                  '        std::fprintf(stderr, "dec_moe_vram: the TMA bulk-copy kernel (kind 1) needs cp.async.bulk + mbarrier: not available on gfx1201\\n");\n'
                  '        std::exit(1);\n'
                  '    }\n'
                  '    if (kind == 1) {\n        if (L.gu_row * kTmaGuRows > (size_t) kTmaStage ||')

RULES = [
    dict(id="P1-alignas-after-__shared__", kind="regex", files=["cuda/dec_moe.cuh", "cuda/gu2.cuh", "cuda/iq_kernels.cu"], count=7,
         pat=r"__shared__ alignas\((\d+)\)", repl=r"alignas(\1) __shared__", sample="__shared__ alignas(16) int x[4];",
         why="nvcc accepts `__shared__ alignas(N) T x[]`; clang parses alignas after a decl-specifier as applying to the TYPE "
             "('alignas attribute cannot be applied to types'). Same meaning, attribute first."),
    dict(id="P2-launch_dependent-plain", kind="blocks", files=["cuda/gu2.cuh"], pairs=[(LAUNCH_DEPENDENT_OLD, LAUNCH_DEPENDENT_NEW)], count=1,
         why="programmatic stream serialization is a CUDA 12 launch attribute; gfx1201 has none, and the shim's cudaLaunchKernelEx "
             "is a fail-loud stub that would silently DROP the kernel launch here."),
    dict(id="P3-dm_vram_launch-cooperative", kind="blocks", files=["cuda/dec_moe.cuh"], pairs=[(VRAM_LAUNCH_OLD, VRAM_LAUNCH_NEW)], count=1,
         why="the persistent VRAM-MoE decode kernel needs a co-resident grid; hipLaunchCooperativeKernel is the HIP spelling. "
             "On failure the donor code exit(1)s, so the failure stays loud."),
    dict(id="P4-globaltimer", kind="regex", files=["cuda/dec_moe.cuh", "cuda/pk_moe.cuh", "impl/kernels.cu", "impl/cpu_rows.cu"], count=9,
         pat=r'asm volatile\("mov\.u64 %0, %{1,2}globaltimer;" : "=l"\((\w+)\)\);', repl=r"\1 = hip_compat::globaltimer_ns();",
         sample='asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));',
         why="PTX %globaltimer (ns) feeds trace/stat counters and spin_k; the device wall clock at a MEASURED constant rate "
             "(HIP_COMPAT_WALLCLOCK_KHZ, checked by tools/port/hip_probe_cell) is the same quantity."),
    dict(id="P5-prefetch-L2", kind="regex", files=["cuda/dec_moe.cuh", "cuda/gu2.cuh", "cuda/iq_kernels.cu", "cuda/pk_moe.cuh"], count=6,
         pat=r'asm volatile\("prefetch\.global\.L2 \[%0\];" ::"l"\(([^;\n]*)\)\);', repl=r"hip_compat::prefetch_l2(\1);",
         sample='asm volatile("prefetch.global.L2 [%0];" ::"l"(p + 1));',
         why="a prefetch is a pure hint with no architectural effect; __builtin_prefetch is the portable hint (perf tuning: plan node D3)."),
    dict(id="P6-griddepcontrol", kind="regex", files=["cuda/gu2.cuh"], count=2,
         pat=r'asm volatile\("griddepcontrol\.launch_dependents;"\);', repl="((void) 0);   /* HIP: no PDL */",
         sample='asm volatile("griddepcontrol.launch_dependents;");',
         why="programmatic dependent launch does not exist on gfx1201; its trigger is a hint whose only effect is earlier overlap."),
    dict(id="P7-ld.acquire", kind="regex", files=["cuda/iq_kernels.cu", "cuda/dec_moe.cuh"], count=2,
         pat=r'asm volatile\("ld\.acquire\.gpu(?:\.global)?\.u32 %0, \[%1\];" : "=r"\((\w+)\) : "l"\((\w+)\) : "memory"\);',
         repl=r"\1 = __hip_atomic_load(\2, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);",
         sample='asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory");',
         why="PTX .gpu scope == HIP agent scope; the doorbell/barrier acquire is the same memory-model operation."),
    dict(id="P8-st.release", kind="regex", files=["cuda/iq_kernels.cu"], count=1,
         pat=r'asm volatile\("st\.release\.gpu\.global\.u32 \[%0\], %1;" ::"l"\((\w+)\), "r"\((\w+)\) : "memory"\);',
         repl=r"__hip_atomic_store(\1, \2, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);",
         sample='asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");',
         why="release store at .gpu scope == agent-scope release store."),
    dict(id="P9-red.release", kind="regex", files=["cuda/iq_kernels.cu"], count=1,
         pat=r'asm volatile\("red\.release\.gpu\.global\.add\.u32 \[%0\], %1;" ::"l"\((\w+)\), "r"\((\w+)\) : "memory"\);',
         repl=r"(void) __hip_atomic_fetch_add(\1, \2, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);",
         sample='asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");',
         why="a reduction is a read-modify-write whose result is dropped: agent-scope release fetch_add."),
    dict(id="P10-atom.acq_rel", kind="regex", files=["cuda/pk_moe.cuh"], count=1,
         pat=r'asm volatile\("atom\.acq_rel\.gpu\.global\.add\.u32 %0, \[%1\], 1;" : "=r"\((\w+)\) : "l"\((\w+)\) : "memory"\);',
         repl=r"\1 = __hip_atomic_fetch_add(\2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);",
         sample='asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(v) : "l"(p) : "memory");',
         why="the arrival counter: acq_rel fetch_add at agent scope returning the old value."),
    dict(id="P11-prmt_sign", kind="blocks", files=["cuda/gu2.cuh"], pairs=[(PRMT_OLD, PRMT_NEW)], count=1,
         why="prmt.b32 d,x,0,0xba98: each result byte is the sign-replicated byte of x (0xff if its top bit is set, else 0); the "
             "portable SWAR form is exact (host-tested: tools/port/hip_compat_host_test.cpp)."),
    dict(id="P12-TMA-asm-stubs", kind="blocks", files=["cuda/dec_moe.cuh"], pairs=TMA_BLOCKS, count=5,
         why="cp.async.bulk + mbarrier (Hopper/Blackwell TMA) have no gfx1201 equivalent. The dec_moe_vram TMA kernel (kind 1) has no "
             "caller in the starlight target; its asm bodies become traps and P13 refuses the launch on the host."),
    dict(id="P13-TMA-kind1-refused", kind="blocks", files=["cuda/dec_moe.cuh"], pairs=[(TMA_REFUSE_OLD, TMA_REFUSE_NEW)], count=1,
         why="a launch of the TMA kernel must refuse loudly on the host (exit 1, message names the missing feature), never trap on the GPU."),
]
RULE_PROFILES = {"default": RULES}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load(dirs):
    texts = {}
    for logical, d in dirs.items():
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            p = os.path.join(d, name)
            if os.path.isfile(p) and name.endswith((".cu", ".cuh", ".h", ".hpp", ".cpp")):
                with open(p, encoding="utf-8") as f:
                    texts[f"{logical}/{name}"] = f.read()
    return texts


def apply_rules(texts, rules=RULES):
    report, ok, hits_by = [], True, {}
    for r in rules:
        hits = 0
        for fn in r["files"]:
            if fn not in texts:
                report.append(f"  RED   {r['id']}: file {fn} missing")
                ok = False
                continue
            if r["kind"] == "regex":
                new, n = re.subn(r["pat"], r["repl"], texts[fn])
            else:
                new, n = texts[fn], 0
                for old, rep in r["pairs"]:
                    c = new.count(old)
                    n += 1 if c == 1 else 0
                    if c == 1:
                        new = new.replace(old, rep)
            texts[fn] = new
            hits += n
        good = hits == r["count"]
        ok &= good
        hits_by[r["id"]] = hits
        report.append(f"  {'GREEN' if good else 'RED  '} {r['id']}: matched {hits}, expected {r['count']}")
    return ok, report, hits_by


def write_tree(texts, out_dir, dirs=DIRS, rules=RULES):
    for key, text in texts.items():
        logical, name = key.split("/", 1)
        if logical not in COPY_ALL and not any(key in r["files"] for r in rules):
            continue
        os.makedirs(os.path.join(out_dir, logical), exist_ok=True)
        dst = os.path.join(out_dir, logical, name)
        if os.path.exists(dst):
            with open(dst, encoding="utf-8") as f:
                if f.read() == text:
                    continue
        with open(dst, "w", encoding="utf-8") as f:
            f.write(text)
    man = {"tool": "tools/port/flash_hipify.py",
           "rules": [{"id": r["id"], "count": r["count"], "why": r["why"]} for r in rules], "files": {}}
    for logical, d in dirs.items():
        od = os.path.join(out_dir, logical)
        if os.path.isdir(od):
            for name in sorted(os.listdir(od)):
                man["files"][f"{logical}/{name}"] = {"src_sha256": sha(os.path.join(d, name)), "out_sha256": sha(os.path.join(od, name))}
    with open(os.path.join(out_dir, "HIPIFY_MANIFEST.json"), "w") as f:
        json.dump(man, f, indent=1)


def check_pins():
    problems = []
    if not os.path.exists(PIN):
        return [f"missing {os.path.relpath(PIN, ROOT)} (run --write-pins once, after reviewing the shadows)"]
    pinned = {}
    for line in open(PIN):
        if line.strip() and not line.startswith("#"):
            h, name = line.split()
            pinned[name] = h
    for donor, shadow in SHADOWED:
        have = sha(os.path.join(ROOT, donor))
        if pinned.get(donor) != have:
            problems.append(f"donor header {donor} changed (sha {have[:12]} != pinned {str(pinned.get(donor))[:12]}): "
                            f"re-review {shadow}, then --write-pins")
    return problems


def write_pins():
    with open(PIN, "w") as f:
        f.write("# sha256 of the donor headers that src/common/hip_shim_gfx1201/slgguf/kernels/ shadows.\n"
                "# A donor update changes the hash and fails tools/port/flash_hipify.py until the shadow is re-reviewed.\n")
        for donor, _ in SHADOWED:
            f.write(f"{sha(os.path.join(ROOT, donor))}  {donor}\n")


PTX_SURVIVOR = re.compile(r'asm\s+(?:volatile\s*)?\(\s*"(?:mov\.u64[^"]*globaltimer|prefetch\.|griddepcontrol|ld\.acquire|st\.release|red\.release|atom\.acq_rel|prmt\.|mbarrier|cp\.async\.bulk|fence\.mbarrier)')
CUDA_ONLY_UNITS = ("impl/tp_xchg.cuh", "impl/tp_kernels.cu", "impl/tp_kernels.h")


def strip_hip_guarded(text):
    out, depth, skip_at = [], 0, None
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith(("#if", "#ifdef", "#ifndef")):
            depth += 1
            if skip_at is None and re.match(r"#\s*if\s+!\s*defined\s*\(\s*__HIP_PLATFORM_AMD__\s*\)\s*(//.*)?$", s):
                skip_at = depth
                continue
        elif s.startswith("#endif"):
            if skip_at is not None and depth == skip_at:
                skip_at = None
                depth -= 1
                continue
            depth -= 1
        if skip_at is None:
            out.append(line)
    return "\n".join(out)


def hip_visible_ptx(tree):
    hits = []
    for name, text in tree.items():
        if name in CUDA_ONLY_UNITS:
            continue
        hits += PTX_SURVIVOR.findall(strip_hip_guarded(text))
    return hits


def selftest(profile="default"):
    rules = RULE_PROFILES[profile]
    print(f"profile {profile}: {len(rules)} rules")
    fails = 0

    def cell(name, cond):
        nonlocal fails
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        fails += 0 if cond else 1

    base = load(DIRS)
    t = dict(base)
    ok, rep, _ = apply_rules(t, rules)
    cell("GREEN: real tree: every rule hits its exact count", ok)
    if not ok:
        print("\n".join(rep))
    for r in rules:
        t = dict(base)
        f0 = r["files"][0]
        if r["kind"] == "regex":
            t[f0] = t[f0] + "\n__global__ void hipify_selftest_extra() { " + r["sample"] + " }\n"
            expect = f"{r['id']}: matched {r['count'] + 1}, expected {r['count']}"
        else:
            old = r["pairs"][0][0]
            assert t[f0].count(old) == 1, f"selftest precondition: {r['id']} first pair must be unique in {f0}"
            mid = len(old) // 2
            t[f0] = t[f0].replace(old, old.replace("(", "( ", 1) if "(" in old else old[:mid] + " " + old[mid:], 1)
            expect = f"{r['id']}: matched {r['count'] - 1}, expected {r['count']}"
        ok2, rep2, _ = apply_rules(t, rules)
        cell(f"RED: {r['id']} drifts -> detected ({expect.split(': ')[1]})", (not ok2) and expect in "\n".join(rep2))
    t = dict(base)
    t["cuda/iq_kernels.cu"] = t["cuda/iq_kernels.cu"].replace("__shared__ alignas(16)", "__shared__ __align__(16)", 1)
    ok3, rep3, _ = apply_rules(t, rules)
    cell("RED: a site disappears (P1: 6 of 7) -> detected", (not ok3) and "P1-alignas-after-__shared__: matched 6, expected 7" in "\n".join(rep3))
    t = dict(base)
    apply_rules(t, rules)
    joined = "\n".join(t.values())
    ptx_left = hip_visible_ptx(t)
    cell("GREEN: no rewritten PTX opcode class survives in the patched tree", not ptx_left)
    probe = 'asm volatile("prefetch.global.L2 [%0];" :: "l"(p));'
    tm = dict(t)
    tm["impl/kernels.cu"] = t["impl/kernels.cu"] + "\n__device__ void hipify_probe(const void* p) { " + probe + " }\n"
    cell("RED: an unguarded PTX prefetch in impl/kernels.cu IS reported as a survivor", bool(hip_visible_ptx(tm)))
    tm["impl/kernels.cu"] = t["impl/kernels.cu"] + "\n#if !defined(__HIP_PLATFORM_AMD__)\n__device__ void hipify_probe(const void* p) { " + probe + " }\n#endif\n"
    cell("GREEN: the same asm inside `#if !defined(__HIP_PLATFORM_AMD__)` is not a survivor", not hip_visible_ptx(tm))
    tm = dict(t)
    tm["impl/tp_xchg.cuh"] = t["impl/tp_xchg.cuh"] + "\n__device__ void hipify_probe(const void* p) { " + probe + " }\n"
    cell("GREEN: the same asm in the CUDA-only impl/tp_xchg.cuh is not a survivor", not hip_visible_ptx(tm))
    cell("GREEN: no CUDA-12 launch API USE left (call, config type, attribute) and no `__shared__ alignas`",
         not re.search(r"cudaLaunchKernelEx\s*\(|cudaLaunchConfig_t\s+\w|cudaLaunchAttribute\s+\w|cudaLaunchAttributeProgrammatic", joined)
         and "__shared__ alignas" not in joined)
    with tempfile.TemporaryDirectory() as td:
        before = {k: sha(os.path.join(DIRS[k.split('/')[0]], k.split('/')[1])) for k in base}
        write_tree(t, td, rules=rules)
        after = {k: sha(os.path.join(DIRS[k.split('/')[0]], k.split('/')[1])) for k in base}
        man = json.load(open(os.path.join(td, "HIPIFY_MANIFEST.json")))
        cell("GREEN: tree + manifest written (impl/kernels.cu patched, donor dir complete)",
             os.path.exists(os.path.join(td, "impl", "kernels.cu")) and os.path.exists(os.path.join(td, "cuda", "gu2.cuh"))
             and "cuda/dec_moe.cuh" in man["files"] and len(man["rules"]) == len(rules))
        cell("GREEN: source files untouched (hashes identical before/after)", before == after)
    pins = check_pins()
    cell("GREEN: shadowed donor headers match the pinned hashes", not pins)
    for p in pins:
        print("    ", p)
    print(f"result: {'all cells passed' if not fails else str(fails) + ' failed'}")
    return fails == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--write-pins", action="store_true")
    ap.add_argument("--profile", choices=sorted(RULE_PROFILES), default="default", help="patch profile (the default one is the only one)")
    a = ap.parse_args()
    if a.write_pins:
        write_pins()
        print(f"wrote {os.path.relpath(PIN, ROOT)}")
        return 0
    if a.selftest:
        results = [selftest(p) for p in RULE_PROFILES] if a.profile == "default" else [selftest(a.profile)]
        return 0 if all(results) else 1
    texts = load(DIRS)
    rules = RULE_PROFILES[a.profile]
    ok, rep, _ = apply_rules(texts, rules)
    print("\n".join(rep))
    pins = check_pins()
    for p in pins:
        print(f"  RED   pin: {p}")
    if not ok or pins:
        return 1
    if a.out:
        write_tree(texts, a.out, rules=rules)
    print(f"hipify OK{' -> ' + a.out if a.out else ' (check only)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
