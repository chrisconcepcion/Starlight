#!/usr/bin/env python3
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
MAKER = os.path.join(HERE, "make_bundle.py")
TRUE = shutil.which("true") or "/bin/true"
FLASH = "flash_next_gen_hip72_star3_0123456789abcdef.bin"
BIG27 = "starlight_serve_nvport2_0123456789abcdef.bin"

fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "  -- " + str(detail)[:400]), flush=True)
    if not ok:
        fails.append(name)


def put(path, mode=0o755):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copy2(TRUE, path)
    os.chmod(path, mode)
    return path


def make(work, name, args, engines_dir):
    out = os.path.join(work, name)
    cmd = [sys.executable, MAKER, "--out", out, "--launcher", os.path.join(work, "launcher")] + args
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=engines_dir)
    return out, r.returncode, r.stdout + r.stderr


def main():
    with tempfile.TemporaryDirectory() as work:
        put(os.path.join(work, "launcher"))
        eng = os.path.join(work, "engines")
        flash = put(os.path.join(eng, FLASH))
        big = put(os.path.join(eng, BIG27))
        reader_elsewhere = put(os.path.join(work, "elsewhere", "flash_vision_cpu"))

        out, rc, log = make(work, "b1", ["--engine", flash, "--reader", reader_elsewhere], eng)
        check("--reader FILE: the maker accepts it", rc == 0, log)
        rd = os.path.join(out, "flash_vision_cpu")
        check("--reader FILE: the reader is in the folder, next to the Flash program", os.path.isfile(rd) and os.path.isfile(os.path.join(out, FLASH)), os.listdir(out) if os.path.isdir(out) else out)
        check("--reader FILE: the reader can run", os.path.isfile(rd) and os.access(rd, os.X_OK))
        try:
            man = json.load(open(os.path.join(out, "lib_manifest.json")))
        except Exception as e:
            man = {}
            check("--reader FILE: the manifest is written", False, e)
        check("--reader FILE: the manifest names the reader and its sha256", bool((man.get("reader") or {}).get("sha256")), man.get("reader"))
        try:
            note = open(os.path.join(out, "BUNDLE.txt")).read()
        except OSError:
            note = ""
        check("--reader FILE: BUNDLE.txt says what the reader is", "flash_vision_cpu" in note, note[:200])

        put(os.path.join(eng, "flash_vision_cpu"))
        out, rc, log = make(work, "b2", ["--engine", flash], eng)
        check("beside the engine: the maker finds the reader", rc == 0 and os.path.isfile(os.path.join(out, "flash_vision_cpu")), log)
        os.remove(os.path.join(eng, "flash_vision_cpu"))

        out, rc, log = make(work, "b3", ["--engine", flash], eng)
        check("no reader anywhere: a Flash bundle is refused", rc != 0, "rc=%s %s" % (rc, log))
        check("no reader anywhere: the refusal names flash_vision_cpu", "flash_vision_cpu" in log, log)
        check("no reader anywhere: no half-made folder is left claiming to be ready", not os.path.exists(os.path.join(out, "lib_manifest.json")), os.listdir(out) if os.path.isdir(out) else "")

        out, rc, log = make(work, "b4", ["--engine", flash, "--no-reader"], eng)
        check("--no-reader: allowed", rc == 0, log)
        check("--no-reader: no reader in the folder", not os.path.exists(os.path.join(out, "flash_vision_cpu")))

        out, rc, log = make(work, "b5", ["--engine", big, "--reader", reader_elsewhere], eng)
        check("27B only: the maker accepts it", rc == 0, log)
        check("27B only: no reader in the folder (nothing there starts it)", not os.path.exists(os.path.join(out, "flash_vision_cpu")), os.listdir(out) if os.path.isdir(out) else "")

        out, rc, log = make(work, "b6", ["--engine", flash, "--engine", big, "--reader", reader_elsewhere], eng)
        check("both families: the reader is in the folder once", rc == 0 and os.path.isfile(os.path.join(out, "flash_vision_cpu")), log)

    print("\n%d check(s) failed" % len(fails) if fails else "\nall checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
