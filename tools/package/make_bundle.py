#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

SYSTEM = re.compile(
    r"^(ld-linux.*|linux-vdso.*|libc\.so.*|libm\.so.*|libdl\.so.*|libpthread\.so.*|librt\.so.*|libresolv\.so.*|libutil\.so.*|"
    r"libnss_.*|libanl\.so.*|libBrokenLocale.*|libmvec\.so.*|libthread_db.*|"
    r"libcuda\.so.*|libnvidia-.*|libnvcuvid.*|libGL.*|libEGL.*|libvulkan.*)$")

GFX = re.compile(rb"amdhsa--(gfx[0-9a-f]{3,4}[a-z]?)")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def ldd(path, libpath=None):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C"}
    cmd = ["ldd", path]
    if libpath:
        cmd = ["/lib64/ld-linux-x86-64.so.2", "--list", "--inhibit-cache", "--inhibit-rpath", path, "--library-path", libpath, path]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if out.returncode != 0 and not out.stdout:
        sys.exit(f"{' '.join(cmd[:2])} {path}: {out.stderr.strip()}")
    res = []
    for ln in out.stdout.splitlines():
        ln = ln.strip()
        m = re.match(r"^(\S+) => (not found)$", ln)
        if m:
            res.append((m.group(1), None))
            continue
        m = re.match(r"^(\S+) => (\S+) \(0x[0-9a-f]+\)$", ln)
        if m:
            res.append((m.group(1), os.path.realpath(m.group(2))))
            continue
        m = re.match(r"^(/\S+) \(0x[0-9a-f]+\)$", ln)
        if m:
            res.append((os.path.basename(m.group(1)), m.group(1)))
    return res


def arches(program):
    with open(program, "rb") as f:
        return sorted({m.decode() for m in GFX.findall(f.read())})


class Store:

    def __init__(self):
        self.seen = {}

    def put(self, src, dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        key = (os.path.getsize(src), os.stat(src).st_mtime_ns, os.path.realpath(src))
        first = self.seen.get(key)
        if first and os.path.exists(first):
            try:
                os.link(first, dst)
                return
            except OSError:
                pass
        shutil.copy2(src, dst)
        self.seen[key] = dst


def copy_data(libdir_src, sub, dest, want, store):
    src = os.path.join(libdir_src, sub, "library")
    if not os.path.isdir(src):
        return 0
    n = 0
    for name in sorted(os.listdir(src)):
        toks = set(re.findall(r"gfx[0-9a-f]{3,4}[a-z]?", name))
        if toks and not (toks & set(want)):
            continue
        p = os.path.join(src, name)
        if os.path.isfile(p):
            store.put(p, os.path.join(dest, sub, "library", name))
            n += 1
    return n


def bundle_program(prog, out, store, want_arch):
    name = os.path.basename(prog)
    dst_prog = os.path.join(out, name)
    shutil.copy2(prog, dst_prog)
    os.chmod(dst_prog, 0o755)
    libs = os.path.join(out, name + ".libs")
    os.makedirs(libs, exist_ok=True)
    rec = {"program": name, "program_sha256": sha256(prog), "libs": [], "data_files": {}}
    missing = []
    for need, real in ldd(prog):
        if SYSTEM.match(need):
            continue
        if real is None:
            missing.append(need)
            continue
        store.put(real, os.path.join(libs, need))
        rec["libs"].append({"name": need, "bytes": os.path.getsize(real), "source": real, "sha256": sha256(real)})
    if missing:
        sys.exit(f"{name}: not found on this machine, cannot bundle: {', '.join(missing)}")
    want = want_arch or arches(prog)
    rec["gpu_arch"] = want
    for lib in rec["libs"]:
        base = lib["name"]
        for lib_prefix, sub in (("librocblas.so", "rocblas"), ("libhipblaslt.so", "hipblaslt")):
            if base.startswith(lib_prefix):
                if not want:
                    sys.exit(f"{name}: uses {sub} but no GPU architecture is known (pass --arch gfx....)")
                rec["data_files"][sub] = copy_data(os.path.dirname(lib["source"]), sub, libs, want, store)
                if rec["data_files"][sub] == 0:
                    sys.exit(f"{name}: no {sub} kernel files for {want} in {os.path.dirname(lib['source'])}")
    return rec


READER = "flash_vision_cpu"


def is_flash(prog):
    return os.path.basename(prog).startswith("flash_next_gen_")


def find_reader(explicit, folders):
    if explicit:
        if not os.path.isfile(explicit):
            sys.exit(f"--reader {explicit}: no such file")
        return explicit
    for d in folders:
        p = os.path.join(d, READER)
        if os.path.isfile(p):
            return p
    return None


def check_reader(out, flash_programs):
    bad = []
    for prog in flash_programs:
        libs = os.path.join(out, os.path.basename(prog) + ".libs")
        for need, real in ldd(os.path.join(out, READER), libpath=libs):
            if SYSTEM.match(need):
                continue
            if real is None:
                bad.append(f"{READER} with {os.path.basename(prog)}: {need}: not found")
            elif not os.path.realpath(real).startswith(os.path.realpath(libs) + os.sep):
                bad.append(f"{READER} with {os.path.basename(prog)}: {need}: comes from {real}, not from the bundle")
    return bad


def check(prog, out):
    libs = os.path.join(out, os.path.basename(prog) + ".libs")
    bad = []
    for need, real in ldd(os.path.join(out, os.path.basename(prog)), libpath=libs):
        if SYSTEM.match(need):
            continue
        if real is None:
            bad.append(f"{need}: not found")
        elif not os.path.realpath(real).startswith(os.path.realpath(libs) + os.sep):
            bad.append(f"{need}: comes from {real}, not from the bundle")
    return bad


NOTE = """Starlight: launcher and engine programs, ready to hand out.

  starlight-launcher              double-click it (or right-click, Run): the Starlight window opens.
                                  Choose the folder that holds your model files, pick a model, press Start engine.
                                  The Requirements box at the top says what, if anything, is missing on this machine.
                                  In a terminal: ./starlight-launcher --open
  <program>.libs/                 the libraries that program needs (do not move them away from it)
{reader}
Needs on the machine: the GPU driver, and a C library at least as new as the one these programs were built with
(glibc {glibc}: Ubuntu 24.04 or newer).  Nothing else has to be installed.
Keep the folder together: the launcher finds the engine programs next to itself.

What is in it is listed in lib_manifest.json (every library, its size and sha256).
"""


READER_NOTE = """  flash_vision_cpu                the picture reader the Flash programs start for a picture (keep it next to them: without it Flash answers text only)
"""


def needed_versions(files):
    gl, cx = "0", "0"
    ver = lambda v: tuple(int(x) for x in v.split("."))
    for p in files:
        out = subprocess.run(["objdump", "-T", p], capture_output=True, text=True).stdout
        for v in re.findall(r"GLIBC_([0-9.]+)", out):
            if ver(v) > ver(gl):
                gl = v
        for v in re.findall(r"GLIBCXX_([0-9.]+)", out):
            if ver(v) > ver(cx):
                cx = v
    return gl, cx


def latest_engines(launcher, folders, allow_unreleased):
    out = subprocess.run([launcher, "--list-engines", *folders], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"{launcher} --list-engines: {out.stderr.strip()}")
    picked = [e for e in json.loads(out.stdout) if e["latest"]]
    if not picked:
        sys.exit(f"no engine program found in {', '.join(folders)}")
    for e in picked:
        kind = "release" if e["release"] else "NOT a release name"
        print(f"latest {e['family']:5s} {e['vendor'] or '?':6s} {os.path.basename(e['path'])}  ({kind})")
        if not e["release"] and not allow_unreleased:
            sys.exit(f"{e['path']} is the newest of its maker but has no release name; pass --engine for it, or --allow-unreleased")
    return [e["path"] for e in picked]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--launcher", required=True)
    ap.add_argument("--engine", action="append", default=[])
    ap.add_argument("--latest-from", action="append", default=[], help="a folder of engine programs: the latest of each family and maker is bundled (the launcher's own choice)")
    ap.add_argument("--allow-unreleased", action="store_true", help="--latest-from may take a program without a release name when its maker has none")
    ap.add_argument("--arch", action="append", help="GPU architecture whose rocBLAS / hipBLASLt files to include (default: read from the program)")
    ap.add_argument("--force", action="store_true", help="the output folder may already exist (its files are overwritten)")
    ap.add_argument("--reader", help=f"the picture reader program of the Flash programs ({READER}); default: the file of that name next to an engine program")
    ap.add_argument("--no-reader", action="store_true", help="a Flash program is bundled on purpose without its picture reader (it will answer text only)")
    a = ap.parse_args()
    if a.latest_from:
        a.engine += latest_engines(a.launcher, a.latest_from, a.allow_unreleased)
    if not a.engine:
        sys.exit("no engine program: give --engine FILE or --latest-from FOLDER")
    if os.path.exists(a.out) and not a.force:
        sys.exit(f"{a.out} exists (use --force)")
    flash = [p for p in a.engine if is_flash(p)]
    reader = None
    if flash and not a.no_reader:
        reader = find_reader(a.reader, [os.path.dirname(os.path.abspath(p)) for p in a.engine] + a.latest_from)
        if not reader:
            sys.exit(f"{os.path.basename(flash[0])} is a Flash program and its picture reader program ({READER}) was not found next to the engine programs: give --reader FILE, "
                     f"or --no-reader to leave pictures out on purpose (without it the Flash program starts text only: \"pictures are OFF\")")
    os.makedirs(a.out, exist_ok=True)
    shutil.copy2(a.launcher, os.path.join(a.out, "starlight-launcher"))
    os.chmod(os.path.join(a.out, "starlight-launcher"), 0o755)
    if reader:
        shutil.copy2(reader, os.path.join(a.out, READER))
        os.chmod(os.path.join(a.out, READER), 0o755)
    store, recs = Store(), []
    for p in a.engine:
        recs.append(bundle_program(p, a.out, store, a.arch))
    gl, cx = needed_versions(a.engine + sorted({l["source"] for r in recs for l in r["libs"]}))
    with open(os.path.join(a.out, "lib_manifest.json"), "w") as f:
        man = {"launcher_sha256": sha256(a.launcher), "needs_glibc": gl, "programs": recs}
        if reader:
            man["reader"] = {"program": READER, "sha256": sha256(reader), "source": reader, "beside": [os.path.basename(p) for p in flash]}
        json.dump(man, f, indent=1)
    with open(os.path.join(a.out, "BUNDLE.txt"), "w") as f:
        f.write(NOTE.format(glibc=gl, reader=READER_NOTE if reader else ""))
    rc = 0
    for p in a.engine:
        bad = check(p, a.out)
        mb = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(os.path.join(a.out, os.path.basename(p) + ".libs")) for fn in fns) / 1e6
        print(f"{os.path.basename(p)}: {len(bad)} problem(s); libraries {mb:.0f} MB" + ("" if not bad else "\n  " + "\n  ".join(bad)))
        rc |= bool(bad)
    if reader:
        bad = check_reader(a.out, flash)
        print(f"{READER}: {len(bad)} problem(s)" + ("" if not bad else "\n  " + "\n  ".join(bad)))
        rc |= bool(bad)
    print(f"needs glibc {gl}; folder {a.out}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
