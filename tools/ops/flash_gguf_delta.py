#!/usr/bin/env python3
import argparse, hashlib, json, lzma, mmap, os, sys, time

CH = 8 << 20
XCH = 64 << 20
XPROBE = 4 << 20


def _np():
    import numpy as np
    return np


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def layout(path):
    sys.path.insert(0, os.environ.get("GGUF_PY", "/home/alice/wt-llama-dflash2/gguf-py"))
    from gguf import GGUFReader
    rd = GGUFReader(path)
    ts = sorted(((t.name, int(t.data_offset), int(t.n_bytes), t.tensor_type.name) for t in rd.tensors), key=lambda x: x[1])
    return int(rd.data_offset), os.path.getsize(path), ts


class Map:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY)
        self.mm = mmap.mmap(self.fd, 0, access=mmap.ACCESS_READ)
        self.size = len(self.mm)

    def view(self, off, n):
        return memoryview(self.mm)[off:off + n]

    def drop(self):
        try:
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass

    def close(self):
        try:
            self.mm.close()
        except BufferError:
            pass
        os.close(self.fd)


def same_bytes(a, b):
    np = _np()
    if len(a) != len(b):
        return False
    for i in range(0, len(a), 64 << 20):
        if not np.array_equal(np.frombuffer(a[i:i + (64 << 20)], dtype=np.uint8), np.frombuffer(b[i:i + (64 << 20)], dtype=np.uint8)):
            return False
    return True


def hashes_of_stream(chunks):
    sha, md5, n = hashlib.sha256(), hashlib.md5(), 0
    for c in chunks:
        sha.update(c)
        md5.update(c)
        n += len(c)
    return n, sha.hexdigest(), md5.hexdigest()


class DamagedPayload(Exception):
    pass


def xor_bytes(a, b):
    if len(a) != len(b):
        raise DamagedPayload("xor operands differ in length (%d, %d)" % (len(a), len(b)))
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(len(a), "little")


def xor_chunks(s, base_map, payload_map):
    n, chunk, p, q = s["len"], s["chunk"], s["payload_off"], 0
    for cl in s["clens"]:
        want = min(chunk, n - q)
        try:
            x = lzma.decompress(bytes(payload_map.view(p, cl)))
        except lzma.LZMAError as e:
            raise DamagedPayload("tensor %s: the compressed chunk at payload offset %d does not expand (%s)" % (s.get("name"), p, e))
        if len(x) != want:
            raise DamagedPayload("tensor %s: chunk expands to %d bytes, expected %d" % (s.get("name"), len(x), want))
        yield xor_bytes(x, base_map.view(s["base_off"] + q, want))
        p += cl
        q += want
    if q != n:
        raise DamagedPayload("tensor %s: chunks cover %d of %d bytes" % (s.get("name"), q, n))


def segment_chunks(segs, header, base_map, payload_map):
    for s in segs:
        k, n = s["kind"], s["len"]
        if k == "header":
            src, off = memoryview(header), 0
        elif k == "base":
            src, off = base_map.view(s["base_off"], n), 0
        elif k == "payload":
            src, off = payload_map.view(s["payload_off"], n), 0
        elif k == "xor":
            yield from xor_chunks(s, base_map, payload_map)
            continue
        elif k == "zeros":
            z = bytes(CH)
            for i in range(0, n, CH):
                yield z[:min(CH, n - i)]
            continue
        else:
            raise ValueError(k)
        for i in range(0, n, CH):
            yield bytes(src[off + i:off + min(n, i + CH)])


def _read(path, off, n):
    fd = os.open(path, os.O_RDONLY)
    try:
        buf = bytearray(n)
        mv, got = memoryview(buf), 0
        while got < n:
            r = os.preadv(fd, [mv[got:]], off + got)
            if r <= 0:
                raise IOError("short read at %d of %s" % (off + got, path))
            got += r
        return buf
    finally:
        os.close(fd)


def _xor_pair(fpath, fo, bpath, bo, n):
    np = _np()
    return np.bitwise_xor(np.frombuffer(_read(fpath, fo, n), dtype=np.uint8), np.frombuffer(_read(bpath, bo, n), dtype=np.uint8)).tobytes()


def _xor_probe(fpath, fo, bpath, bo, n):
    m = min(n, XPROBE)
    return len(lzma.compress(_xor_pair(fpath, fo, bpath, bo, m), preset=6)) / float(m)


def _xor_compress(fpath, fo, bpath, bo, n):
    return lzma.compress(_xor_pair(fpath, fo, bpath, bo, n), preset=6)


def make(a):
    np = _np()
    fdata, fsize, ftens = layout(a.final)
    bdata, bsize, btens = layout(a.base)
    bidx = {n: (o, nb, ty) for n, o, nb, ty in btens}
    fm, bm = Map(a.final), Map(a.base)
    os.makedirs(a.out, exist_ok=True)
    pre = os.path.join(a.out, a.name + ".delta")
    with open(pre + ".header.bin", "wb") as f:
        f.write(bytes(fm.view(0, fdata)))
    segs = [{"kind": "header", "len": fdata}]
    pos, poff, changed, same = fdata, 0, [], 0
    pf = open(pre + ".payload.bin", "wb")
    t0 = time.time()
    ex, xraw, xcomp, xn = None, 0, 0, 0
    if a.xor:
        from concurrent.futures import ProcessPoolExecutor
        ex = ProcessPoolExecutor(max_workers=a.xor_procs)
    for i, (name, off, nb, ty) in enumerate(ftens):
        if off < pos:
            sys.exit("tensor %s overlaps the previous one" % name)
        if off > pos:
            gap = fm.view(pos, off - pos)
            if not np.frombuffer(gap, dtype=np.uint8).any():
                segs.append({"kind": "zeros", "len": off - pos})
            else:
                segs.append({"kind": "payload", "len": off - pos, "payload_off": poff, "what": "gap"})
                pf.write(bytes(gap))
                poff += off - pos
        fv = fm.view(off, nb)
        b = bidx.get(name)
        if b is not None and b[1] == nb and b[2] == ty and same_bytes(fv, bm.view(b[0], nb)):
            segs.append({"kind": "base", "len": nb, "base_off": b[0], "name": name})
            same += 1
        else:
            done = False
            if ex is not None and b is not None and b[1] == nb and b[2] == ty:
                ratio = ex.submit(_xor_probe, a.final, off, a.base, b[0], nb).result()
                if ratio < a.xor_max_ratio:
                    cuts = [(i, min(a.xor_chunk, nb - i)) for i in range(0, nb, a.xor_chunk)]
                    comps = [f.result() for f in [ex.submit(_xor_compress, a.final, off + i, a.base, b[0] + i, n) for i, n in cuts]]
                    clen = sum(len(c) for c in comps)
                    if clen < a.xor_max_ratio * nb:
                        segs.append({"kind": "xor", "len": nb, "base_off": b[0], "payload_off": poff, "name": name, "chunk": a.xor_chunk, "clens": [len(c) for c in comps]})
                        for c in comps:
                            pf.write(c)
                        poff += clen
                        xraw, xcomp, xn = xraw + nb, xcomp + clen, xn + 1
                        changed.append(name)
                        done = True
            if not done:
                segs.append({"kind": "payload", "len": nb, "payload_off": poff, "name": name})
                pf.write(bytes(fv))
                poff += nb
                changed.append(name)
        pos = off + nb
        if i % 100 == 0:
            log("  %4d / %d tensors, %d changed so far, payload %.2f GiB  (%.0f s)" % (i + 1, len(ftens), len(changed), poff / 2**30, time.time() - t0))
    if fsize > pos:
        tail = fm.view(pos, fsize - pos)
        if not np.frombuffer(tail, dtype=np.uint8).any():
            segs.append({"kind": "zeros", "len": fsize - pos})
        else:
            segs.append({"kind": "payload", "len": fsize - pos, "payload_off": poff, "what": "tail"})
            pf.write(bytes(tail))
            poff += fsize - pos
    pf.close()
    if ex is not None:
        ex.shutdown()
        log("xor: %d tensors stored as lzma(FINAL xor BASE): %.3f GiB -> %.3f GiB (%.1f x smaller)" % (xn, xraw / 2**30, xcomp / 2**30, xraw / max(1, xcomp)))
    fm.drop()
    bm.drop()
    log("%d tensors identical to the base, %d changed (%s), payload %.3f GiB; verifying the reconstruction" % (same, len(changed), ", ".join(changed[:3]) + (" ..." if len(changed) > 3 else ""), poff / 2**30))
    header = open(pre + ".header.bin", "rb").read()
    pmap = Map(pre + ".payload.bin") if poff else None
    n, sha, md5 = hashes_of_stream(segment_chunks(segs, header, bm, pmap))
    assert n == fsize, (n, fsize)
    fn, fsha, fmd5 = hashes_of_stream(bytes(fm.view(i, min(CH, fsize - i))) for i in range(0, fsize, CH))
    if (n, sha, md5) != (fn, fsha, fmd5):
        sys.exit("REFUSED: header + segments do not reproduce %s (sha256 %s, expected %s)" % (a.final, sha, fsha))
    bn, bsha, bmd5 = hashes_of_stream(bytes(bm.view(i, min(CH, bsize - i))) for i in range(0, bsize, CH))
    rec = {"name": a.name, "final": {"file": os.path.basename(a.final), "bytes": fsize, "sha256": fsha, "md5": fmd5}, "base": {"file": os.path.basename(a.base), "bytes": bsize, "sha256": bsha, "md5": bmd5},
           "header_bytes": fdata, "payload_bytes": poff, "tensors": len(ftens), "tensors_changed": changed, "segments": segs}
    if xn:
        rec["xor"] = {"tensors": xn, "raw_bytes": xraw, "stored_bytes": xcomp, "codec": "lzma/xz preset 6, independent chunks", "chunk": a.xor_chunk}
    json.dump(rec, open(pre + ".json", "w"), indent=0)
    for m in (pmap, fm, bm):
        if m is not None:
            m.drop()
            m.close()
    log("FINAL %s: %d B, md5 %s, sha256 %s;  BASE %s md5 %s" % (os.path.basename(a.final), fsize, fmd5, fsha, os.path.basename(a.base), bmd5))
    log("wrote %s.{header.bin,payload.bin,json}: payload %d B (%.1f %% of FINAL)" % (pre, poff, 100.0 * poff / fsize))
    return 0


def apply(a):
    pre = os.path.join(a.delta, a.name + ".delta")
    rec = json.load(open(pre + ".json"))
    segs = rec["segments"]
    bsz = os.path.getsize(a.base)
    if bsz != rec["base"]["bytes"]:
        sys.exit("REFUSED: %s is %d bytes, the delta was made against a %d-byte base (%s, md5 %s)" % (a.base, bsz, rec["base"]["bytes"], rec["base"]["file"], rec["base"]["md5"]))
    if a.check_base:
        bm = Map(a.base)
        n, sha, md5 = hashes_of_stream(bytes(bm.view(i, min(CH, bsz - i))) for i in range(0, bsz, CH))
        bm.close()
        if md5 != rec["base"]["md5"]:
            sys.exit("REFUSED: base md5 %s, expected %s (%s)" % (md5, rec["base"]["md5"], rec["base"]["file"]))
        log("base md5 ok")
    header = open(pre + ".header.bin", "rb").read()
    bm = Map(a.base)
    pmap = Map(pre + ".payload.bin") if rec["payload_bytes"] else None
    part = a.out + ".partial"
    sha, md5, n, t0, last = hashlib.sha256(), hashlib.md5(), 0, time.time(), time.time()
    try:
        with (open(os.devnull, "wb") if a.verify_only else open(part, "wb")) as out:
            for c in segment_chunks(segs, header, bm, pmap):
                out.write(c)
                sha.update(c)
                md5.update(c)
                n += len(c)
                if time.time() - last > 30:
                    last = time.time()
                    log("  %.2f / %.2f GiB  %.0f MB/s" % (n / 2**30, rec["final"]["bytes"] / 2**30, n / 1e6 / (time.time() - t0)))
            out.flush()
            if not a.verify_only:
                os.fsync(out.fileno())
    except DamagedPayload as e:
        if not a.verify_only and os.path.exists(part):
            os.remove(part)
        sys.exit("REFUSED: damaged payload -- %s; nothing was left behind" % e)
    bm.close()
    if pmap is not None:
        pmap.close()
    want = rec["final"]
    if (n, sha.hexdigest(), md5.hexdigest()) != (want["bytes"], want["sha256"], want["md5"]):
        if not a.verify_only:
            os.remove(part)
        sys.exit("REFUSED: rebuilt %d B sha256 %s md5 %s; expected %d B %s %s -- wrong base file or a damaged payload; nothing was left behind" % (n, sha.hexdigest(), md5.hexdigest(), want["bytes"], want["sha256"], want["md5"]))
    if a.verify_only:
        log("OK (verify-only, nothing written): the rebuild of %s is %d B, md5 %s" % (want["file"], n, md5.hexdigest()))
        return 0
    os.replace(part, a.out)
    log("OK: %s rebuilt, %d B, md5 %s (%s)" % (a.out, n, md5.hexdigest(), want["file"]))
    return 0


def selftest():
    import shutil, subprocess, tempfile
    np = _np()
    sys.path.insert(0, os.environ.get("GGUF_PY", "/home/alice/wt-llama-dflash2/gguf-py"))
    from gguf import GGUFWriter, GGUFReader
    rng = np.random.default_rng(5)
    d = tempfile.mkdtemp(prefix="gdelta_selftest_", dir=os.environ.get("GSHIP_TMP", "/var/tmp"))
    try:
        import gguf

        def write(path, names, over, kv):
            w = GGUFWriter(path, "starlight-selftest")
            w.add_name("selftest " + kv)
            for nm in names:
                data = over.get(nm)
                if data is None:
                    data = np.random.default_rng(sum(map(ord, nm))).integers(0, 256, size=(7, 96 + 32 * (len(nm) % 3)), dtype=np.uint8)
                w.add_tensor(nm, data, raw_shape=data.shape, raw_dtype=gguf.GGMLQuantizationType.I8)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file(progress=False)
            w.close()
        base, final = os.path.join(d, "base.gguf"), os.path.join(d, "final.gguf")
        names = ["blk.%d.t%d.weight" % (i, j) for i in range(3) for j in range(2)] + ["starlight.ablate_r"]
        write(base, names, {}, "base")
        changed = {"blk.1.t0.weight": rng.integers(0, 256, size=(7, 96), dtype=np.uint8), "blk.2.t1.weight": rng.integers(0, 256, size=(7, 128), dtype=np.uint8)}
        write(final, [n for n in names if n != "starlight.ablate_r"] + ["blk.9.new.weight"], dict(changed, **{"blk.9.new.weight": rng.integers(0, 256, size=(5, 64), dtype=np.uint8)}), "final -- longer name")
        me = [sys.executable, os.path.abspath(__file__)]
        out = os.path.join(d, "delta")
        r = subprocess.run(me + ["make", "--final", final, "--base", base, "--out", out, "--name", "T"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        rec = json.load(open(os.path.join(out, "T.delta.json")))
        ok = True

        def check(nm, cond):
            nonlocal ok
            ok &= bool(cond)
            print("  [%s] %s" % ("GREEN" if cond else "RED  ", nm), flush=True)
        check("make: exactly the 2 modified tensors + the new one are in the payload", sorted(rec["tensors_changed"]) == ["blk.1.t0.weight", "blk.2.t1.weight", "blk.9.new.weight"])
        rebuilt = os.path.join(d, "rebuilt.gguf")
        r = subprocess.run(me + ["apply", "--base", base, "--delta", out, "--name", "T", "--out", rebuilt], capture_output=True, text=True)
        check("apply: the rebuilt file is byte-identical to FINAL", r.returncode == 0 and open(rebuilt, "rb").read() == open(final, "rb").read())
        far = os.path.join(d, "far.gguf")
        wrapper = ("import sys, runpy; sys.modules['numpy'] = None; sys.modules['gguf'] = None; sys.argv = ['x', 'apply', '--base', %r, '--delta', %r, '--name', 'T', '--out', %r]; "
                   "runpy.run_path(%r, run_name='__main__')") % (base, out, far, os.path.abspath(__file__))
        r = subprocess.run([sys.executable, "-c", wrapper], capture_output=True, text=True)
        check("apply on the standard library alone (numpy and gguf blocked): rebuilt == FINAL", r.returncode == 0 and open(far, "rb").read() == open(final, "rb").read())
        vo = subprocess.run(me + ["apply", "--base", base, "--delta", out, "--name", "T", "--out", os.path.join(d, "never.gguf"), "--verify-only"], capture_output=True, text=True)
        check("apply --verify-only: GREEN and writes nothing", vo.returncode == 0 and "verify-only" in vo.stdout and not os.path.exists(os.path.join(d, "never.gguf")) and not os.path.exists(os.path.join(d, "never.gguf.partial")))
        pp = os.path.join(out, "T.delta.payload.bin")
        raw = bytearray(open(pp, "rb").read())
        raw[3] ^= 0xFF
        open(pp, "wb").write(raw)
        bad = os.path.join(d, "bad.gguf")
        r = subprocess.run(me + ["apply", "--base", base, "--delta", out, "--name", "T", "--out", bad], capture_output=True, text=True)
        check("RED: a damaged payload is refused and leaves no file behind", r.returncode != 0 and "REFUSED" in (r.stdout + r.stderr) and not os.path.exists(bad) and not os.path.exists(bad + ".partial"))
        raw[3] ^= 0xFF
        open(pp, "wb").write(raw)
        base2 = os.path.join(d, "base2.gguf")
        shutil.copy(base, base2)
        rd = GGUFReader(base2)
        t0 = [t for t in rd.tensors if t.name == "blk.0.t1.weight"][0]
        with open(base2, "r+b") as f:
            f.seek(int(t0.data_offset) + 5)
            f.write(b"\x7e\x7e\x7e")
        r = subprocess.run(me + ["apply", "--base", base2, "--delta", out, "--name", "T", "--out", bad], capture_output=True, text=True)
        check("RED: a base that differs in one tensor is refused", r.returncode != 0 and "REFUSED" in (r.stdout + r.stderr) and not os.path.exists(bad))
        r = subprocess.run(me + ["apply", "--base", base2, "--check-base", "--delta", out, "--name", "T", "--out", bad], capture_output=True, text=True)
        check("RED: --check-base names the md5 mismatch before the rebuild", r.returncode != 0 and "base md5" in (r.stdout + r.stderr))
        reg = os.path.join(d, "reg.gguf")
        write(reg, [n for n in names if n != "starlight.ablate_r"], {}, "base")
        r = subprocess.run(me + ["make", "--final", reg, "--base", base, "--out", out, "--name", "R"], capture_output=True, text=True)
        rr = json.load(open(os.path.join(out, "R.delta.json")))
        r2 = subprocess.run(me + ["apply", "--base", base, "--delta", out, "--name", "R", "--out", os.path.join(d, "reg2.gguf")], capture_output=True, text=True)
        check("make/apply: FINAL = BASE minus a tensor -> empty payload, rebuilt == FINAL", r.returncode == 0 and rr["payload_bytes"] == 0 and r2.returncode == 0 and open(reg, "rb").read() == open(os.path.join(d, "reg2.gguf"), "rb").read())
        rng2 = np.random.default_rng(11)
        xbase_t = {"x.sparse.weight": rng2.integers(0, 256, size=(64, 1024), dtype=np.uint8), "x.dense.weight": rng2.integers(0, 256, size=(64, 1024), dtype=np.uint8),
                   "x.same.weight": rng2.integers(0, 256, size=(32, 512), dtype=np.uint8)}
        sp = xbase_t["x.sparse.weight"].copy()
        flat = sp.reshape(-1)
        idx = rng2.choice(flat.size, size=flat.size // 50, replace=False)
        flat[idx] ^= rng2.integers(1, 8, size=idx.size).astype(np.uint8)
        xfinal_t = {"x.sparse.weight": sp, "x.dense.weight": rng2.integers(0, 256, size=(64, 1024), dtype=np.uint8), "x.same.weight": xbase_t["x.same.weight"]}
        xb, xf = os.path.join(d, "xbase.gguf"), os.path.join(d, "xfinal.gguf")
        write(xb, list(xbase_t), xbase_t, "xor base")
        write(xf, list(xbase_t), xfinal_t, "xor final")
        xo, po = os.path.join(d, "xdelta"), os.path.join(d, "pdelta")
        r = subprocess.run(me + ["make", "--final", xf, "--base", xb, "--out", xo, "--name", "X", "--xor", "--xor-procs", "2", "--xor-chunk", "16384"], capture_output=True, text=True)
        r0 = subprocess.run(me + ["make", "--final", xf, "--base", xb, "--out", po, "--name", "X"], capture_output=True, text=True)
        assert r.returncode == 0 and r0.returncode == 0, r.stdout + r.stderr + r0.stdout + r0.stderr
        rx, rp = json.load(open(os.path.join(xo, "X.delta.json"))), json.load(open(os.path.join(po, "X.delta.json")))
        kinds = {s.get("name"): s["kind"] for s in rx["segments"] if s.get("name")}
        check("--xor: sparse tensor = xor, re-quantised tensor = payload, identical tensor = base", kinds == {"x.sparse.weight": "xor", "x.dense.weight": "payload", "x.same.weight": "base"})
        xs = [s for s in rx["segments"] if s["kind"] == "xor"][0]
        check("--xor: the sparse tensor is stored in under a third of its bytes in %d independent chunks, the payload is smaller than without --xor" % len(xs["clens"]),
              sum(xs["clens"]) < xs["len"] / 3 and len(xs["clens"]) == 4 and rx["payload_bytes"] < rp["payload_bytes"])
        xr = os.path.join(d, "xrebuilt.gguf")
        wrapper = ("import sys, runpy; sys.modules['numpy'] = None; sys.modules['gguf'] = None; sys.argv = ['x', 'apply', '--base', %r, '--delta', %r, '--name', 'X', '--out', %r]; "
                   "runpy.run_path(%r, run_name='__main__')") % (xb, xo, xr, os.path.abspath(__file__))
        r = subprocess.run([sys.executable, "-c", wrapper], capture_output=True, text=True)
        check("--xor: apply on the standard library alone (lzma included): rebuilt == FINAL", r.returncode == 0 and open(xr, "rb").read() == open(xf, "rb").read())
        xp = os.path.join(xo, "X.delta.payload.bin")
        raw = bytearray(open(xp, "rb").read())
        k = xs["payload_off"] + xs["clens"][0] + 9
        raw[k] ^= 0x55
        open(xp, "wb").write(raw)
        bad2 = os.path.join(d, "xbad.gguf")
        r = subprocess.run(me + ["apply", "--base", xb, "--delta", xo, "--name", "X", "--out", bad2], capture_output=True, text=True)
        check("RED: a damaged compressed chunk is refused and leaves no file behind", r.returncode != 0 and "REFUSED" in (r.stdout + r.stderr) and not os.path.exists(bad2) and not os.path.exists(bad2 + ".partial"))
        raw[k] ^= 0x55
        open(xp, "wb").write(raw)
        xb2 = os.path.join(d, "xbase2.gguf")
        shutil.copy(xb, xb2)
        t1 = [t for t in GGUFReader(xb2).tensors if t.name == "x.sparse.weight"][0]
        with open(xb2, "r+b") as f:
            f.seek(int(t1.data_offset) + 100)
            f.write(b"\x01\x02\x03")
        r = subprocess.run(me + ["apply", "--base", xb2, "--delta", xo, "--name", "X", "--out", bad2], capture_output=True, text=True)
        check("RED: a base whose xor-ed tensor differs is refused (the sha256 of the rebuild does not match)", r.returncode != 0 and "REFUSED" in (r.stdout + r.stderr) and not os.path.exists(bad2))
        print("flash_gguf_delta selftest:", "GREEN" if ok else "RED")
        return 0 if ok else 1
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--final", required=True)
    m.add_argument("--base", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--name", required=True)
    m.add_argument("--xor", action="store_true", help="store a changed tensor as lzma(FINAL xor BASE) when the base has the same tensor (type, size) and that is smaller than --xor-max-ratio")
    m.add_argument("--xor-procs", type=int, default=8)
    m.add_argument("--xor-chunk", type=int, default=XCH, help="bytes per independent lzma chunk")
    m.add_argument("--xor-max-ratio", type=float, default=0.6)
    p = sub.add_parser("apply")
    p.add_argument("--base", required=True)
    p.add_argument("--delta", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--check-base", action="store_true", help="md5 the whole base first (minutes on 65 GiB)")
    p.add_argument("--verify-only", action="store_true", help="stream the rebuild through the hashes without writing OUT (no disk needed): exit 0 only when it equals the final file")
    a = ap.parse_args()
    return make(a) if a.cmd == "make" else apply(a)


if __name__ == "__main__":
    sys.exit(main())
