#!/usr/bin/env python3
import argparse, concurrent.futures as cf, datetime, hashlib, json, os, re, struct, sys, threading, time
import urllib.request

BASE = "https://huggingface.co"
UA = {"User-Agent": "starlight-hf-pull/1"}
CHUNK = 1 << 20
SYNC_EVERY = 128 << 20


def get(url, rng=None, timeout=60):
    h = dict(UA)
    if rng:
        h["Range"] = f"bytes={rng[0]}-" + (str(rng[1]) if rng[1] is not None else "")
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout)


def retry(fn, what, tries=8):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            wait = min(60, 2 ** k)
            log(f"{what}: {type(e).__name__}: {e} (try {k + 1}/{tries}, waiting {wait}s)")
            time.sleep(wait)
    raise SystemExit(f"{what}: giving up")


LOG_LOCK = threading.Lock()


def log(msg):
    with LOG_LOCK:
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class Bucket:

    def __init__(self, bps):
        self.bps, self.t, self.lock = bps, time.monotonic(), threading.Lock()

    def wait(self, n):
        if not self.bps:
            return
        with self.lock:
            self.t = max(self.t, time.monotonic() - 1.0) + n / self.bps
            d = self.t - time.monotonic()
        if d > 0:
            time.sleep(d)


def drop_cache(fd):
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def model_info(repo):
    def f():
        with get(f"{BASE}/api/models/{repo}?blobs=true") as r:
            return json.load(r)
    return retry(f, "model info")


def sha_of_file(path, bucket=None):
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    try:
        off = 0
        while True:
            b = os.pread(fd, 8 << 20, off)
            if not b:
                break
            h.update(b)
            off += len(b)
            if off % SYNC_EVERY < (8 << 20):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return h.hexdigest()


def pull_file(repo, rel, size, sha, dest, bucket):
    path = os.path.join(dest, rel)
    part = path + ".part"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) == size:
        return "present"
    url = f"{BASE}/{repo}/resolve/main/{rel}"
    h = hashlib.sha256()
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        os.remove(part)
        have = 0
    if have:
        fd = os.open(part, os.O_RDONLY)
        off = 0
        while off < have:
            b = os.pread(fd, min(8 << 20, have - off), off)
            h.update(b)
            off += len(b)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    fd = os.open(part, os.O_WRONLY | os.O_CREAT)
    try:
        t0, got0 = time.time(), have
        since_sync = 0
        while have < size:
            def open_():
                return get(url, (have, None), timeout=90)
            resp = retry(open_, f"{rel} @ {have}")
            try:
                while True:
                    b = resp.read(CHUNK)
                    if not b:
                        break
                    bucket.wait(len(b))
                    os.pwrite(fd, b, have)
                    h.update(b)
                    have += len(b)
                    since_sync += len(b)
                    if since_sync >= SYNC_EVERY:
                        drop_cache(fd)
                        since_sync = 0
            except Exception as e:
                log(f"{rel}: stream broke at {have}: {type(e).__name__}: {e}; resuming")
                time.sleep(2)
            finally:
                resp.close()
        drop_cache(fd)
    finally:
        os.close(fd)
    if have != size:
        raise SystemExit(f"{rel}: size {have} != {size}")
    if sha and h.hexdigest() != sha:
        os.rename(part, part + ".BADHASH")
        raise SystemExit(f"{rel}: sha256 {h.hexdigest()} != hub {sha} (kept as .BADHASH)")
    os.rename(part, path)
    dt = max(time.time() - t0, 1e-9)
    return f"ok {(size - got0) / dt / 1e6:.0f} MB/s"


def pull_all(a):
    info = model_info(a.repo)
    sibs = [s for s in info["siblings"] if not (a.skip and re.search(a.skip, s["rfilename"]))]
    sibs.sort(key=lambda s: s["rfilename"])
    total = sum(s.get("size", 0) for s in sibs)
    os.makedirs(a.dest, exist_ok=True)
    json.dump({"repo": a.repo, "sha": info.get("sha"), "files": [{k: s.get(k) for k in ("rfilename", "size", "lfs")} for s in sibs], "fetched": datetime.datetime.now().astimezone().isoformat(timespec="seconds")},
              open(os.path.join(a.dest, "REPO_MANIFEST.json"), "w"), indent=1)
    log(f"{a.repo} @ {info.get('sha')}: {len(sibs)} files, {total / 1e9:.1f} GB -> {a.dest} (rate {a.rate_mb} MB/s, {a.streams} streams)")
    if a.verify_only:
        bad = 0
        for s in sibs:
            p = os.path.join(a.dest, s["rfilename"])
            want = (s.get("lfs") or {}).get("sha256")
            if not os.path.exists(p):
                log(f"MISSING {s['rfilename']}")
                bad += 1
            elif want:
                got = sha_of_file(p)
                log(f"{'OK     ' if got == want else 'BADHASH'} {s['rfilename']}")
                bad += got != want
        raise SystemExit(1 if bad else 0)
    bucket = Bucket(a.rate_mb * 1e6)
    done = [0]
    t0 = time.time()

    def one(s):
        rel, size = s["rfilename"], s.get("size", 0)
        r = pull_file(a.repo, rel, size, (s.get("lfs") or {}).get("sha256"), a.dest, bucket)
        done[0] += size
        log(f"{rel} {size / 1e9:.2f} GB {r}   [{done[0] / 1e9:.1f} / {total / 1e9:.1f} GB, {done[0] / max(time.time() - t0, 1) / 1e6:.0f} MB/s overall]")
    with cf.ThreadPoolExecutor(a.streams) as ex:
        list(ex.map(one, sibs))
    log("== pull_all done")


def st_header(url):
    def f():
        with get(url, (0, 7)) as r:
            n = struct.unpack("<Q", r.read(8))[0]
        with get(url, (8, 8 + n - 1)) as r:
            return n, json.loads(r.read())
    return retry(f, "safetensors header")


def pull_tensors(a):
    info = model_info(a.repo)
    idx = retry(lambda: json.load(get(f"{BASE}/{a.repo}/resolve/main/model.safetensors.index.json")), "index")
    pat = re.compile(a.tensors)
    want = sorted(k for k in idx["weight_map"] if pat.search(k))
    log(f"{len(want)} tensors match {a.tensors!r} in {len(set(idx['weight_map'][k] for k in want))} shards")
    shards = sorted(set(idx["weight_map"][k] for k in want))
    heads = {}
    for sh in shards:
        heads[sh] = st_header(f"{BASE}/{a.repo}/resolve/main/{sh}")
    plan = []
    for k in want:
        sh = idx["weight_map"][k]
        n, hdr = heads[sh]
        t = hdr[k]
        s, e = t["data_offsets"]
        plan.append((k, sh, 8 + n + s, e - s, t["dtype"], t["shape"]))
    out_hdr, off = {}, 0
    for k, sh, s, nb, dt, shp in plan:
        out_hdr[k] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + nb]}
        off += nb
    out_hdr["__metadata__"] = {"format": "pt", "source": f"{a.repo}@{info.get('sha')}", "selection": a.tensors}
    hb = json.dumps(out_hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    os.makedirs(a.dest, exist_ok=True)
    out = os.path.join(a.dest, a.out)
    part = out + ".part"
    log(f"writing {out}: {off / 1e9:.2f} GB of tensor data, header {len(hb)} B")
    base = 8 + len(hb)
    fd = os.open(part, os.O_RDWR | os.O_CREAT)
    os.pwrite(fd, struct.pack("<Q", len(hb)) + hb, 0)
    os.ftruncate(fd, base + off)
    marks_path = out + ".marks.json"
    marks = json.load(open(marks_path)) if os.path.exists(marks_path) else {}
    bucket = Bucket(a.rate_mb * 1e6)
    lock = threading.Lock()

    def one(item):
        k, sh, s, nb, dt, shp = item
        if k in marks and marks[k]["nbytes"] == nb:
            return k, "present"
        h = hashlib.sha256()
        pos, since = 0, 0
        dst = base + out_hdr[k]["data_offsets"][0]
        url = f"{BASE}/{a.repo}/resolve/main/{sh}"
        while pos < nb:
            resp = retry(lambda: get(url, (s + pos, s + nb - 1), timeout=90), f"{k} @ {pos}")
            try:
                while pos < nb:
                    b = resp.read(min(CHUNK, nb - pos))
                    if not b:
                        break
                    bucket.wait(len(b))
                    os.pwrite(fd, b, dst + pos)
                    h.update(b)
                    pos += len(b)
                    since += len(b)
                    if since >= SYNC_EVERY:
                        with lock:
                            drop_cache(fd)
                        since = 0
            except Exception as e:
                log(f"{k}: stream broke at {pos}: {type(e).__name__}: {e}; resuming")
                time.sleep(2)
            finally:
                resp.close()
        with lock:
            marks[k] = {"nbytes": nb, "sha256": h.hexdigest(), "shard": sh, "dtype": dt, "shape": shp}
            json.dump(marks, open(marks_path, "w"), indent=1)
        return k, f"{nb / 1e6:.0f} MB"
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.streams) as ex:
        for k, r in ex.map(one, plan):
            log(f"{k}: {r}")
    drop_cache(fd)
    os.close(fd)
    os.rename(part, out)
    prov = {"source": f"{a.repo}@{info.get('sha')}", "selection": a.tensors, "bytes": os.path.getsize(out), "sha256": sha_of_file(out), "tensors": marks,
            "fetched": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "seconds": round(time.time() - t0, 1)}
    json.dump(prov, open(out + ".provenance.json", "w"), indent=1)
    log(f"== pull_tensors done: {out} ({prov['bytes'] / 1e9:.2f} GB, {prov['seconds']} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--tensors")
    ap.add_argument("--out", default="subset.safetensors")
    ap.add_argument("--rate-mb", type=float, default=200.0, help="total MB/s over all streams (0 = unthrottled)")
    ap.add_argument("--streams", type=int, default=3)
    ap.add_argument("--skip", default="")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    if a.tensors:
        pull_tensors(a)
    elif a.all:
        pull_all(a)
    else:
        ap.error("--all or --tensors REGEX")


if __name__ == "__main__":
    main()
