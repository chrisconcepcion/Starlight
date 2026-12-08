from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.artifact.container import Artifact, ArtifactWriter, ResourceSpec, TensorObject, TensorSpec
from tools.artifact.payload_census import census as payload_census


def md5_full(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--base", required=True, help="the artifact whose text path is kept (its picture part is the defective one)")
    ap.add_argument("--donor", required=True, help="an artifact whose picture part passes the census")
    ap.add_argument("--cross-check", action="append", default=[], help="more clean artifacts: their vision objects must equal the donor's byte for byte")
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()
    staging = args.dst + ".partial"
    if os.path.exists(args.dst):
        sys.exit(f"refusing to overwrite existing {args.dst}")
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)

    base = Artifact.open(args.base)
    donor = Artifact.open(args.donor)
    identity = base.identity
    base_objs = list(base.objects)
    base_by_name = {o.name: o for o in base_objs}
    base_vision = [o for o in base_objs if o.name.startswith("vision/")]
    donor_by_name = {o.name: o for o in donor.objects if o.name.startswith("vision/")}
    assert len(base_vision) == 333 and {o.name for o in base_vision} == set(donor_by_name), "base and donor do not hold the same 333 vision objects"
    base_bytes = sum(o.bytes for o in base_objs)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(args.dst))).free
    assert free > base_bytes + (2 << 30), f"disk too tight: {free / 1e9:.1f} GB free, need {base_bytes / 1e9:.1f} GB + margin"
    print(f"base: {len(base_objs)} objects {base_bytes / 1e9:.3f} GB identity {identity.model_id}/{identity.weights_id}; donor identity {donor.identity.model_id}/{donor.identity.weights_id}; "
          f"disk free {free / 1e9:.1f} GB", flush=True)

    dcensus = payload_census(donor, prefix="vision/")
    assert dcensus.clean, f"D0 FAILED: the donor's own vision census has {len(dcensus.defects)} defects"
    for o in base_vision:
        d = donor_by_name[o.name]
        assert isinstance(o, TensorObject) and isinstance(d, TensorObject), o.name
        assert (o.format, tuple(o.shape), o.layout, o.bytes) == (d.format, tuple(d.shape), d.layout, d.bytes), (o.name, (o.format, o.shape, o.layout, o.bytes), (d.format, d.shape, d.layout, d.bytes))
    print(f"D0 OK: the donor's vision census is clean ({dcensus.tensors} tensors); D1 OK: names, formats, shapes, layouts and sizes equal the base's", flush=True)
    pre = payload_census(base, prefix="vision/")
    print(f"base vision census: {len(pre.defects)} defective tensors of {pre.tensors}", flush=True)

    cross = {}
    for p in args.cross_check:
        other = Artifact.open(p)
        same = 0
        for name, d in donor_by_name.items():
            a, b = donor.payload(d), other.payload(name)
            if bytes(a) == bytes(b):
                same += 1
            a.release()
            b.release()
        assert same == len(donor_by_name), f"P6 FAILED: {p}: only {same} of {len(donor_by_name)} vision objects equal the donor's"
        cross[p] = same
        try:
            other.close()
        except BufferError:
            pass
        print(f"P6 OK: {p}: all {same} vision objects byte-equal to the donor's", flush=True)

    exact = zeroed = partial = 0
    for o in base_vision:
        have = np.frombuffer(base.payload(o), dtype=np.uint8)
        want = np.frombuffer(donor.payload(donor_by_name[o.name]), dtype=np.uint8)
        nonzero = have != 0
        assert bool((have[nonzero] == want[nonzero]).all()), f"P3 FAILED: {o.name}: the base has non-zero bytes that differ from the donor's"
        if bool((have == want).all()):
            exact += 1
        elif not nonzero.any():
            zeroed += 1
        else:
            partial += 1
        del have, want, nonzero
    print(f"P3 OK: base vision = zeroed copy of the donor's tower: {exact} exact, {partial} partially zero (truncation boundary), {zeroed} fully zero (of {len(base_vision)})", flush=True)

    specs_out = []
    for o in base_objs:
        if isinstance(o, TensorObject):
            specs_out.append(TensorSpec(o.name, tuple(o.shape), o.format, o.layout))
        else:
            specs_out.append(ResourceSpec(o.name, o.encoding, o.bytes))
    try:
        writer = ArtifactWriter(staging, identity, specs_out)
        for n, o in enumerate(base_objs, 1):
            src, art = (donor_by_name[o.name], donor) if o.name.startswith("vision/") else (o, base)
            view = art.payload(src)
            writer.write(o.name, bytes(view))
            view.release()
            if n % 300 == 0:
                print(f"... wrote {n}/{len(base_objs)}", flush=True)
        writer.finish()
    except BaseException:
        try:
            os.remove(staging)
        except OSError:
            pass
        raise
    print(f"staging written: {os.path.getsize(staging) / 1e9:.3f} GB at {time.perf_counter() - t0:.0f}s", flush=True)

    out = Artifact.open(staging)
    verified = False
    try:
        assert [o.to_json() for o in out.objects] == [o.to_json() for o in base_objs], "P1 FAILED: directory differs"
        assert out.identity == identity
        print("P1 OK: directory identical to the base", flush=True)
        compared = 0
        for o in base_objs:
            if o.name.startswith("vision/"):
                a, b = donor.payload(donor_by_name[o.name]), out.payload(o)
                same = bytes(a) == bytes(b)
                assert same, f"graft FAILED: vision object differs from the donor's: {o.name}"
            else:
                a, b = base.payload(o), out.payload(o)
                same = bytes(a) == bytes(b)
                assert same, f"P2 FAILED: non-vision object differs: {o.name}"
                compared += 1
            a.release()
            b.release()
        print(f"P2 OK: {compared} non-vision objects byte-equal to the base; the 333 vision objects byte-equal to the donor's", flush=True)
        full = payload_census(out)
        assert full.clean, f"P5 FAILED (whole artifact): {[f.name for f in full.defects][:5]}"
        print(f"P5 OK: payload census clean on the whole artifact ({full.tensors} tensors; pad-row tensors {[f.name for f in full.pad_rows]})", flush=True)
        verified = True
    finally:
        try:
            out.close()
        except BufferError:
            pass
        if not verified:
            try:
                os.remove(staging)
                print(f"verification failed: removed {staging}", flush=True)
            except OSError:
                pass
    for a in (base, donor):
        try:
            a.close()
        except BufferError:
            pass
    os.replace(staging, args.dst)
    out_md5 = md5_full(args.dst)
    out_size = os.path.getsize(args.dst)
    print(f"RENAMED -> {args.dst} ({out_size / 1e9:.3f} GB, md5 {out_md5})", flush=True)
    prov = {
        "tool": "tools/convert/qwen3_8_27b/vision_graft_donor.py",
        "rule": "the text path is byte-copied from the base; the vision tower is byte-copied from a donor whose census is clean and whose tower equals the other clean artifacts' byte for byte (one BF16 quantization)",
        "reason": "the base's vision payload is a truncated copy (zeroed pages); see tools/artifact/payload_census.py, K37",
        "base": {"path": args.base, "md5": md5_full(args.base), "size": os.path.getsize(args.base)},
        "donor": {"path": args.donor, "md5": md5_full(args.donor), "size": os.path.getsize(args.donor)},
        "cross_check": {k: v for k, v in cross.items()},
        "out": {"path": args.dst, "size": out_size, "md5": out_md5},
        "identity": {"model_id": identity.model_id, "weights_id": identity.weights_id},
        "proofs": {"D0_donor_census_clean": True, "D1_same_specs": True, "P1_directory_identical": True, "P2_non_vision_objects_byte_equal": compared,
                   "P3_base_vision_is_zeroed_copy": {"exact": exact, "partial": partial, "all_zero": zeroed}, "P5_census_clean": True},
        "base_vision_census": {"defective_tensors": len(pre.defects)},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    json.dump(prov, open(args.dst + ".provenance.json", "w"), indent=1)
    print(f"provenance -> {args.dst}.provenance.json; total {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
