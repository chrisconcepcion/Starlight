#!/usr/bin/env python3
"""Install the one program (starlight-engine) under the two names the Launcher already knows.

The one program holds the 27B server and the Flash program.  The Launcher decides which family a program is for from its FILE NAME (apps/launcher/supported.go, engines.go), so for
the first release the one file is stored twice in the bank folder: once under a Flash name and once under a 27B name.  The second name is a hard link (no second 426 MB) or, across
file systems, a copy.  Nothing about the Launcher has to change, and the program picks its family from the name it was started under.

  python3 tools/one_program/install_one_program.py PROGRAM [--bank DIR] [--release N] [--allow-dirty] [--dry-run]
  python3 tools/one_program/install_one_program.py --self-test

  PROGRAM        the starlight-engine file you built (build/apps/starlight-engine) or a banked copy
  --bank DIR     the folder the Launcher reads (default ~/artifacts_bin)
  --release N    name the pair as release N: flash_next_gen_nv_cuda120a_starN_<sha16>.bin and starlight_serve_nvstarN_<commit7>_<sha16>.bin (the Launcher offers a release before an
                 experiment); without it the names are an experiment (star / nvone), which never replaces a release on its own
  --allow-dirty  install a program built from a tree with uncommitted changes (refused by default: such a file cannot be built again)
  --dry-run      say what would be written, write nothing

It asks the program three questions that touch no card (--version, --which-family --print-serves, --which-family --banner) and refuses a file that is not the one program, so an old
Flash-only or 27B-only program can never be installed under both names by mistake.  It then reads the file itself (tools/ops/check_iq_program.py): a program that holds the IQ refusal
text, or has no IQ kernels inside, would refuse the 27B IQ-A file on a card and is refused too.
Exit 0 = installed (or already there), 1 = refused, 2 = could not run.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

VERSION_RE = re.compile(r"^starlight-engine commit=([0-9a-f]{40}) branch=(\S+) dirty=([01]) families=27b,flash backend=cuda$")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "ops"))
import check_iq_program


def ask(program: Path, *args: str) -> tuple[int, str]:
    r = subprocess.run([str(program), *args], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    return r.returncode, (r.stdout or "").strip()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def names_for(commit: str, sha16: str, release: int | None) -> tuple[str, str]:
    """(Flash name, 27B name).  Release N: star<N> / nvstar<N> (a release word of the Launcher); else the experiment words star / nvone."""
    flash_word = f"star{release}" if release is not None else "star"
    serve_word = f"nvstar{release}" if release is not None else "nvone"
    return (f"flash_next_gen_nv_cuda120a_{flash_word}_{sha16}.bin", f"starlight_serve_{serve_word}_{commit[:7]}_{sha16}.bin")


def check_program(program: Path, allow_dirty: bool) -> tuple[str | None, str]:
    """(commit, why-refused).  The three questions; none of them opens a card."""
    if not program.is_file() or not os.access(program, os.X_OK):
        return None, f"{program} is not an executable file"
    try:
        rc, out = ask(program, "--version")
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"{program} did not answer --version ({e})"
    m = VERSION_RE.match(out.splitlines()[0] if out else "")
    if rc != 0 or not m:
        return None, f"{program} is not the one program: --version said {out[:120]!r}, expected 'starlight-engine commit=... families=27b,flash backend=cuda'"
    if m.group(3) == "1" and not allow_dirty:
        return None, f"{program} was built from a tree with uncommitted changes (dirty=1): it cannot be built again; use --allow-dirty to install it anyway"
    for args, want in ((("--which-family", "--print-serves"), "27b"), (("--which-family", "--banner"), "flash")):
        rc, out = ask(program, *args)
        try:
            got = json.loads(out).get("family")
        except (ValueError, AttributeError):
            got = None
        if rc != 0 or got != want:
            return None, f"{program} {' '.join(args)} said {out[:100]!r}, expected family {want}"
    try:
        iq_ok, iq_line = check_iq_program.verdict(str(program), need_kernels=True)
    except OSError as e:
        return None, f"{program} could not be read for the IQ check ({e})"
    if not iq_ok:
        return None, f"{iq_line.split(' | ', 1)[1]}: this program would refuse the 27B IQ-A file on a card (tools/ops/check_iq_program.py {program})"
    return m.group(1), ""


def install(program: Path, bank: Path, release: int | None, allow_dirty: bool, dry: bool, say=print) -> int:
    commit, why = check_program(program, allow_dirty)
    if commit is None:
        say(f"REFUSED: {why}")
        return 1
    sha = sha256_of(program)
    flash_name, serve_name = names_for(commit, sha[:16], release)
    say(f"program {program} sha256 {sha[:16]}... commit {commit[:10]}")
    say(f"  Flash name: {flash_name}")
    say(f"  27B name:   {serve_name}")
    if dry:
        say("dry run: nothing written")
        return 0
    bank.mkdir(parents=True, exist_ok=True)
    first = bank / flash_name
    second = bank / serve_name
    if first.exists() and first.stat().st_size == program.stat().st_size and sha256_of(first) == sha:
        say(f"  {first.name} is already there (same bytes)")
    elif first.exists():
        say(f"REFUSED: {first} exists with other bytes; a name carries the file's own hash, so this should not happen: look at it before anything is overwritten")
        return 1
    else:
        tmp = bank / (first.name + ".part")
        shutil.copyfile(program, tmp)
        os.chmod(tmp, 0o755)
        os.replace(tmp, first)
        say(f"  wrote {first.name}")
    if second.exists():
        if sha256_of(second) != sha:
            say(f"REFUSED: {second} exists with other bytes; look at it before anything is overwritten")
            return 1
        say(f"  {second.name} is already there (same bytes)")
    else:
        try:
            os.link(first, second)
            say(f"  linked {second.name} to {first.name} (same file, no second copy)")
        except OSError:
            shutil.copyfile(first, second)
            os.chmod(second, 0o755)
            say(f"  copied {second.name} (the bank does not allow a hard link)")
    for helper in ("flash_vision_cpu",):
        if not (bank / helper).exists():
            say(f"NOTE: {helper} (the picture reader) is not in {bank}: Flash starts with pictures need it in the same folder as the program")
    return 0


FAKE = """#!/bin/sh
# stand-in for the one program: answers the three questions the installer asks
%(iqline)s
case "$*" in
  "--version") echo "starlight-engine commit=%(commit)s branch=test dirty=%(dirty)s families=%(fam)s backend=cuda" ;;
  "--which-family --print-serves") echo '{"family":"%(serve)s","how":"--print-serves"}' ;;
  "--which-family --banner") echo '{"family":"%(flash)s","how":"--banner"}' ;;
  *) echo "usage: stand-in" ; exit 2 ;;
esac
"""


def _go_regex(source: str, name: str) -> re.Pattern:
    m = re.search(r"\b" + re.escape(name) + r"\s*=\s*regexp\.MustCompile\(`([^`]+)`\)", source)
    if not m:
        raise SystemExit(f"self-test: could not find {name} in the Launcher source: the Launcher's naming moved, this cell must be read again")
    return re.compile(m.group(1))


def self_test() -> int:
    bad: list[str] = []

    def expect(what: str, ok: bool) -> None:
        print(("   ok  " if ok else "   FAIL ") + what)
        if not ok:
            bad.append(what)

    commit = "e0be00e22380ddb70e5c8b907340786259719f6b"
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)

        def fake(name: str, **kw) -> Path:
            vals = dict(commit=commit, dirty="0", fam="27b,flash", serve="27b", flash="flash",
                        iqline="# the stand-in carries the names the file check looks for: " + " ".join(k.decode() for k in check_iq_program.KERNELS))
            vals.update(kw)
            p = d / name
            p.write_text(FAKE % vals)
            p.chmod(0o755)
            return p

        good = fake("good")
        bank = d / "bank"
        lines: list[str] = []
        rc = install(good, bank, None, False, False, say=lines.append)
        sha16 = sha256_of(good)[:16]
        expect("a good program installs (rc 0)", rc == 0)
        flash_p = bank / f"flash_next_gen_nv_cuda120a_star_{sha16}.bin"
        serve_p = bank / f"starlight_serve_nvone_{commit[:7]}_{sha16}.bin"
        expect("the Flash name and the 27B name are both there, executable", flash_p.is_file() and serve_p.is_file() and os.access(flash_p, os.X_OK) and os.access(serve_p, os.X_OK))
        expect("the two names are one file (same inode) in a bank that allows links", os.stat(flash_p).st_ino == os.stat(serve_p).st_ino)
        expect("no half-written .part file is left", not list(bank.glob("*.part")))
        lines2: list[str] = []
        rc2 = install(good, bank, None, False, False, say=lines2.append)
        expect("a second run is a no-op: rc 0, both names reported as already there", rc2 == 0 and sum("already there" in l for l in lines2) == 2)
        shutil.rmtree(bank)
        rc3 = install(good, bank, 3, False, False, say=lambda s: None)
        expect("--release 3 writes star3 / nvstar3 names", rc3 == 0 and (bank / f"flash_next_gen_nv_cuda120a_star3_{sha16}.bin").is_file()
               and (bank / f"starlight_serve_nvstar3_{commit[:7]}_{sha16}.bin").is_file())
        expect("--dry-run writes nothing", install(good, d / "bank_dry", None, False, True, say=lambda s: None) == 0 and not (d / "bank_dry").exists())

        old_flash = fake("old_flash", fam="flash", serve="refused")
        expect("a program whose --version does not name both families is refused", install(old_flash, d / "b2", None, False, False, say=lambda s: None) == 1 and not (d / "b2").exists())
        liar = fake("liar", serve="flash")
        expect("a program that answers family flash for the 27B question is refused", install(liar, d / "b3", None, False, False, say=lambda s: None) == 1)
        stub_like = fake("stub_like", iqline="# " + check_iq_program.REFUSAL.decode() + " (bind)")
        expect("a program that answers all three questions but holds the IQ refusal text and no IQ kernels is refused",
               install(stub_like, d / "b_stub", None, False, False, say=lambda s: None) == 1 and not (d / "b_stub").exists())
        no_kernels = fake("no_kernels", iqline="# no IQ kernels in this one")
        expect("a program without the IQ kernels is refused even when it holds no refusal text",
               install(no_kernels, d / "b_nok", None, False, False, say=lambda s: None) == 1 and not (d / "b_nok").exists())
        refusal_lines: list[str] = []
        install(stub_like, d / "b_stub2", None, False, False, say=refusal_lines.append)
        expect("the refusal says why in words (the refusal text and the missing kernels)",
               bool(refusal_lines) and "refusal text" in refusal_lines[0] and "kernels missing" in refusal_lines[0])
        dirty = fake("dirty", dirty="1")
        expect("a dirty build is refused by default", install(dirty, d / "b4", None, False, False, say=lambda s: None) == 1 and not (d / "b4").exists())
        expect("a dirty build is installed with --allow-dirty", install(dirty, d / "b5", None, True, False, say=lambda s: None) == 0)
        expect("a missing file is refused", install(d / "nope", d / "b6", None, False, False, say=lambda s: None) == 1)
        script = d / "plain.sh"
        script.write_text("#!/bin/sh\necho hello\n")
        script.chmod(0o755)
        expect("a program that is not the one program (says something else) is refused", install(script, d / "b7", None, False, False, say=lambda s: None) == 1)
        b8 = d / "b8"
        b8.mkdir()
        (b8 / f"flash_next_gen_nv_cuda120a_star_{sha16}.bin").write_text("other bytes")
        expect("an existing file under the target name with other bytes is never overwritten", install(good, b8, None, False, False, say=lambda s: None) == 1
               and (b8 / f"flash_next_gen_nv_cuda120a_star_{sha16}.bin").read_text() == "other bytes")

    src = "".join((REPO / "apps" / "launcher" / f).read_text() for f in ("supported.go", "engines.go"))
    flash_re, serve_re, release_re = _go_regex(src, "flashEngineRe"), _go_regex(src, "engineNameRe"), _go_regex(src, "releaseWordRe")
    for rel in (None, 1, 12):
        fn, sn = names_for(commit, "0123456789abcdef", rel)
        is_release = lambda name: any(release_re.match(w) for w in name[:-4].split("_"))
        expect(f"release={rel}: the Flash name matches the Launcher's Flash program pattern", bool(flash_re.match(fn)))
        expect(f"release={rel}: the 27B name matches the Launcher's 27B program pattern", bool(serve_re.match(sn)) and not flash_re.match(sn))
        expect(f"release={rel}: both names are {'a release' if rel is not None else 'an experiment'} by the Launcher's release rule", is_release(fn) == (rel is not None) and is_release(sn) == (rel is not None))
    print("install_one_program self-test: " + ("ALL OK" if not bad else f"{len(bad)} FAILED"))
    return 0 if not bad else 1


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    if "-h" in argv or "--help" in argv or not argv:
        print(__doc__)
        return 0 if argv else 2
    opts = {"--bank": None, "--release": None}
    pos: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--bank", "--release"):
            if i + 1 >= len(argv):
                print(f"{a} needs a value", file=sys.stderr)
                return 2
            opts[a] = argv[i + 1]
            i += 2
            continue
        if a.startswith("--"):
            if a not in ("--allow-dirty", "--dry-run"):
                print(f"I do not know the switch {a} (--help lists them)", file=sys.stderr)
                return 2
        else:
            pos.append(a)
        i += 1
    if len(pos) != 1:
        print("give the program file to install (see --help)", file=sys.stderr)
        return 2
    release = None
    if opts["--release"] is not None:
        if not opts["--release"].isdigit():
            print("--release wants a number, for example --release 1", file=sys.stderr)
            return 2
        release = int(opts["--release"])
    bank = Path(opts["--bank"]) if opts["--bank"] else Path.home() / "artifacts_bin"
    try:
        return install(Path(pos[0]), bank, release, "--allow-dirty" in argv, "--dry-run" in argv)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"could not run: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
