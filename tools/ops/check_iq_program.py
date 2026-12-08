#!/usr/bin/env python3
"""check_iq_program.py -- an NVIDIA engine program that is meant to serve IQ weights (the 27B IQ-A file) really carries them.

A program built without the CUDA IQ kernels refuses the IQ-A file at start-up ("IQ4_XS / IQ3_S / IQ3_XXS weights are not
supported on this backend (bind)").  This check reads the program file itself (no card, no model, about a second) and answers two questions:

  1. the IQ refusal text is NOT in the program (a program that holds it refuses every IQ-A file);
  2. the IQ kernels ARE in the program: the names iq_gemv_kernel, iq_mma_kernel and iq_wide_kernel are in its CUDA registration table
     (skip this with --no-kernels for a program that is not meant to serve IQ weights, for example a Flash-only program).

  python3 tools/ops/check_iq_program.py PROGRAM [PROGRAM ...]
  python3 tools/ops/check_iq_program.py --no-kernels PROGRAM [PROGRAM ...]
  python3 tools/ops/check_iq_program.py --selftest

Exit 0 = every program passes, 1 = a program refuses IQ weights or has no IQ kernels (named, with the reason), 2 = a file cannot be read.
--selftest writes small made-up program files: the stub-shaped one (refusal text, no kernels) is RED, a program with the kernels and no
refusal is GREEN, one kernel missing is RED, kernels plus refusal text is RED, a Flash-style file passes only with --no-kernels.  It can fail.
"""
import argparse
import mmap
import os
import sys
import tempfile

REFUSAL = b"IQ4_XS / IQ3_S / IQ3_XXS weights are not supported on this backend"
KERNELS = (b"iq_gemv_kernel", b"iq_mma_kernel", b"iq_wide_kernel")


def inspect(path):
    """(has_refusal_text, [kernel names found]) of the program file at `path`; raises OSError if it cannot be read."""
    if os.path.getsize(path) == 0:
        return False, []
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        return m.find(REFUSAL) >= 0, [k.decode() for k in KERNELS if m.find(k) >= 0]


def verdict(path, need_kernels=True):
    """(ok, one line) for one program."""
    refusal, found = inspect(path)
    problems = []
    if refusal:
        problems.append("it holds the IQ refusal text: every IQ-A file is refused when the server starts")
    if need_kernels and len(found) != len(KERNELS):
        missing = [k.decode() for k in KERNELS if k.decode() not in found]
        problems.append("IQ kernels missing from the program (%s): the CUDA IQ kernels were not linked in" % ", ".join(missing))
    if problems:
        return False, "FAIL %s | %s" % (path, "; ".join(problems))
    return True, "OK   %s | no IQ refusal text%s" % (path, " | IQ kernels present: %d of %d" % (len(found), len(KERNELS)) if need_kernels else " (kernels not required)")


def selftest():
    failures = []

    def expect(name, ok, detail=""):
        print(("   ok: " if ok else "   FAILED: ") + name + ("" if ok else "  " + detail))
        if not ok:
            failures.append(name)

    pad = b"\x7fELF" + b"\0" * 4096
    with tempfile.TemporaryDirectory() as d:
        def make(name, *chunks):
            p = os.path.join(d, name)
            with open(p, "wb") as f:
                f.write(pad + b"".join(c + b"\0" + pad for c in chunks))
            return p

        good = make("good.bin", *KERNELS, b"some other kernel names")
        stub = make("stub.bin", REFUSAL + b" (bind): use the HIP (RX 9070 XT) build", b"iq_prewarm")
        both = make("both.bin", *KERNELS, REFUSAL)
        one_missing = make("one_missing.bin", KERNELS[0], KERNELS[1])
        flash = make("flash.bin", b"flash next kernels only")
        empty = os.path.join(d, "empty.bin")
        open(empty, "wb").close()

        expect("a program with the three IQ kernels and no refusal text is GREEN", verdict(good)[0], verdict(good)[1])
        ok, line = verdict(stub)
        expect("the stub-shaped program (refusal text, no kernels) is RED and says both reasons",
               (not ok) and "refusal text" in line and "kernels missing" in line, line)
        ok, line = verdict(both)
        expect("kernels together with the refusal text are RED (the refusal still wins at bind)", (not ok) and "refusal text" in line, line)
        ok, line = verdict(one_missing)
        expect("one IQ kernel missing is RED and names it", (not ok) and KERNELS[2].decode() in line, line)
        expect("a Flash-style program without IQ kernels is RED by default", not verdict(flash)[0])
        expect("... and GREEN with --no-kernels (it must only be free of the refusal text)", verdict(flash, need_kernels=False)[0])
        expect("... but the stub-shaped program stays RED even with --no-kernels", not verdict(stub, need_kernels=False)[0])
        expect("an empty file is RED, not an error", not verdict(empty)[0])
        try:
            verdict(os.path.join(d, "missing.bin"))
            expect("a missing file raises OSError (exit 2 in main)", False)
        except OSError:
            expect("a missing file raises OSError (exit 2 in main)", True)
    print("selftest: %s" % ("all ok" if not failures else "%d FAILED: %s" % (len(failures), "; ".join(failures))))
    return 0 if not failures else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("programs", nargs="*")
    ap.add_argument("--no-kernels", action="store_true", help="only check that the refusal text is absent")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.programs:
        ap.error("name at least one program file, or --selftest")
    code = 0
    for p in a.programs:
        try:
            ok, line = verdict(p, need_kernels=not a.no_kernels)
        except OSError as e:
            print("CANNOT READ %s: %s" % (p, e))
            return 2
        print(line)
        if not ok:
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
