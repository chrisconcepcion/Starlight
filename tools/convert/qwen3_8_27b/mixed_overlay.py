#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools" / "eval" / "kld27"))
from tools.artifact.layouts import dequantize_row_split, encode_row_split, row_split_geometry
from tools.artifact.numeric import QUANT_FORMATS
from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B

GATE_ROWS, GATE_COLS = 34816, 5120
GU_NAME = re.compile(r"^text/layers/(\d+)/mlp/gate_up$")
FORMAT_OF_BITS = {3: "Q3G64_F16S", 4: "Q4G64_F16S", 5: "Q5G64_F16S", 6: "Q6G64_F16S"}


def parse_plan(spec: str) -> dict[int, tuple[int, str]]:
    plan: dict[int, tuple[int, str]] = {}
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        rng, rest = part.split("=")
        bits_s, src = rest.split(":")
        bits = int(bits_s)
        if bits not in (3, 4) or src not in ("gptq", "rtn"):
            raise SystemExit("mixed_overlay: bad gate_up plan item %r (bits 3|4, source gptq|rtn)" % part)
        a, _, b = rng.partition("-")
        for layer in range(int(a), int(b or a) + 1):
            if layer in plan:
                raise SystemExit("mixed_overlay: layer %d named twice in --gateup" % layer)
            plan[layer] = (bits, src)
    return plan


NATIVE_BLOCKSCALE = ("NVFP4", "MXFP4", "MXFP4V2")
DOOR_OBJECTS = ("text/output_head", "text/draft_head")


def door_contract(objects: list[dict]) -> list[str]:
    by = {o["name"]: o for o in objects}
    out = []
    for n in DOOR_OBJECTS:
        o = by.get(n)
        if o is None:
            continue
        native = o.get("format") in NATIVE_BLOCKSCALE
        has_div = (n + "/input_scale_divisor") in by
        if native and not has_div:
            out.append("%s is %s (native block-scale) but %s/input_scale_divisor is missing" % (n, o["format"], n))
        if not native and has_div:
            out.append("%s is %s (integer format) but %s/input_scale_divisor is still there: the loader would take the native door and refuse" % (n, o.get("format"), n))
    return out


def payload_bytes(bits: int, shape) -> int:
    return row_split_geometry(QUANT_FORMATS[FORMAT_OF_BITS[bits]], tuple(shape)).payload_bytes


def gptq_codes_for_layer(codes_dir: Path, layer: int, bits: int):
    cs, ss = [], []
    for which in ("gate", "up"):
        z = np.load(codes_dir / ("blk.%d.ffn_%s.q%d.npz" % (layer, which, bits)))
        c, s = torch.from_numpy(z["codes"]), torch.from_numpy(z["scales"])
        assert c.dtype == torch.int8 and s.dtype == torch.float16 and tuple(c.shape) == (GATE_ROWS // 2, GATE_COLS), (which, c.dtype, tuple(c.shape))
        cs.append(c)
        ss.append(s)
    codes = torch.cat(cs, dim=0)
    scales = torch.cat(ss, dim=0)
    lo, hi = {3: (-4, 3), 4: (-8, 7)}[bits]
    assert int(codes.min()) >= lo and int(codes.max()) <= hi, "layer %d: codes outside the %d-bit range" % (layer, bits)
    return codes.reshape(GATE_ROWS, GATE_COLS // 64, 64), scales


def build(args) -> int:
    base, out = Path(args.base), Path(args.out)
    directory, poff = B.parse_container(base)
    by_name = {o["name"]: o for o in directory["objects"]}
    plan = parse_plan(args.gateup) if args.gateup else {}
    codes_dir = Path(args.codes_dir) if args.codes_dir else None
    if any(src == "gptq" for _, src in plan.values()) and codes_dir is None:
        raise SystemExit("mixed_overlay: --codes-dir is required for gptq layers")
    targets: dict[str, dict] = {}
    for layer, (bits, src) in sorted(plan.items()):
        name = "text/layers/%d/mlp/gate_up" % layer
        o = by_name.get(name)
        if o is None or o.get("kind") != "tensor" or tuple(o["shape"]) != (GATE_ROWS, GATE_COLS):
            raise SystemExit("mixed_overlay: base has no %s of shape %s" % (name, (GATE_ROWS, GATE_COLS)))
        if o["format"] not in ("Q3G64_F16S", "Q4G64_F16S"):
            raise SystemExit("mixed_overlay: base %s is %s, expected Q3G64_F16S/Q4G64_F16S" % (name, o["format"]))
        targets[name] = {"kind": "gate_up", "layer": layer, "bits": bits, "src": src, "format": FORMAT_OF_BITS[bits]}
    if args.head:
        o = by_name["text/output_head"]
        targets["text/output_head"] = {"kind": "head", "bits": args.head, "src": "rtn", "format": FORMAT_OF_BITS[args.head]}
        assert o["format"] == "MXFP4V2" and tuple(o["shape"])[1] == 5120, (o["format"], o["shape"])
    if not targets:
        raise SystemExit("mixed_overlay: nothing to do (--gateup / --head)")

    new_dir = json.loads(json.dumps(directory))
    dropped = set()
    if args.head:
        dropped.add("text/output_head/input_scale_divisor")
    new_dir["objects"] = [o for o in new_dir["objects"] if o["name"] not in dropped]
    for no in new_dir["objects"]:
        t = targets.get(no["name"])
        if t:
            no["format"] = t["format"]
            no["layout"] = "row-split-k128-v1"
            no["bytes"] = payload_bytes(t["bits"], no["shape"])
    violations = door_contract(new_dir["objects"])
    if violations:
        raise SystemExit("mixed_overlay: the new directory breaks the loader's door contract: " + "; ".join(violations))
    cursor = 0
    for no in new_dir["objects"]:
        if "offset" in no:
            align = 1 if no.get("kind") == "resource" else B.OBJ_ALIGN
            cursor = (cursor + align - 1) // align * align
            no["offset"] = cursor
            cursor += no["bytes"]
    out_json = json.dumps(new_dir, ensure_ascii=False, separators=(",", ":")).encode()
    new_poff = (B.PREFIX.size + len(out_json) + B.PAYLOAD_ALIGNMENT - 1) // B.PAYLOAD_ALIGNMENT * B.PAYLOAD_ALIGNMENT
    total = new_poff + cursor
    base_total = base.stat().st_size
    print("base %s (%d bytes)\noutput %d bytes (%+.3f GB); %d gate_up object(s) replaced%s" % (base, base_total, total, (total - base_total) / 1e9, sum(1 for t in targets.values() if t["kind"] == "gate_up"), ", head re-baked at %d bits" % args.head if args.head else ""), flush=True)
    if args.dry_run:
        return 0
    st = os.statvfs(out.parent)
    free = st.f_bavail * st.f_frsize
    if free < total + (2 << 30):
        raise SystemExit("not enough free space for output + 2 GiB margin (disk law: df first)")

    reader = keep_arr = None
    needs_bf16 = any(t["src"] == "rtn" for t in targets.values())
    if needs_bf16:
        reader = B.LocalSafetensors(args.source_dir) if args.source_dir else B.RemoteSafetensors()
    if args.head:
        keep_arr = B.load_keep_arr(base, directory, poff)
        print("keep-set rebuilt: %d rows" % len(keep_arr), flush=True)

    part = Path(str(out) + ".partial")
    mm = np.memmap(base, dtype=np.uint8, mode="r")
    old_by_name = {o["name"]: o for o in directory["objects"]}
    stats: dict[str, dict] = {}
    expected_dequant: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    t0 = time.time()
    with part.open("wb") as dst:
        dst.write(B.PREFIX.pack(B.MAGIC, len(out_json)))
        dst.write(out_json)
        dst.truncate(total)
        for no in new_dir["objects"]:
            if "offset" not in no:
                continue
            o = old_by_name[no["name"]]
            n = no["name"]
            dst.seek(new_poff + no["offset"])
            t = targets.get(n)
            if t is None:
                remaining, src_off, pos = o["bytes"], poff + o["offset"], 0
                while remaining > 0:
                    k = min(1 << 22, remaining)
                    dst.write(mm[src_off + pos: src_off + pos + k].tobytes())
                    pos += k
                    remaining -= k
                continue
            R, C = no["shape"]
            fmt = t["format"]
            base_pay = bytes(mm[poff + o["offset"]: poff + o["offset"] + o["bytes"]])
            vr = args.verify_rows
            if t["kind"] == "gate_up":
                if t["src"] == "gptq":
                    codes, scales = gptq_codes_for_layer(codes_dir, t["layer"], t["bits"])
                else:
                    import gptq_gateup as GQ
                    w = B.materialize_bf16(n, reader).to(torch.float32)
                    assert tuple(w.shape) == (R, C), (n, tuple(w.shape))
                    codes, scales = GQ.rtn_codes(w, t["bits"])
                    del w
                base_vals = (B.decode_q3_payload(base_pay, (R, C))[:vr] if o["format"] == "Q3G64_F16S"
                             else dequantize_row_split(base_pay, "Q4G64_F16S", (R, C), dtype=torch.float32)[:vr])
                thr = 0.90
            else:
                w_bf = B.materialize_any(n, reader, keep_arr, R)
                assert tuple(w_bf.shape) == (R, C), (n, tuple(w_bf.shape))
                base_vals = B.decode_payload_v2(base_pay, R, C, slice(0, vr))
                cs_base = B.cosine(base_vals, w_bf[:vr].to(torch.float32))
                if cs_base < 0.98:
                    raise SystemExit("MAPPING PROOF FAILED (head): cos(base head rows, BF16 source) = %.4f < 0.98" % cs_base)
                import gptq_gateup as GQ
                codes, scales = GQ.rtn_codes(w_bf.to(torch.float32), t["bits"])
                del w_bf
                thr = 0.98
            new_vals = (codes[:vr].float() * scales[:vr].float().unsqueeze(-1)).reshape(-1, C)
            cs = B.cosine(new_vals, base_vals)
            if cs < thr:
                raise SystemExit("MAPPING PROOF FAILED %s: cos(new values, base values) = %.4f < %.2f" % (n, cs, thr))
            payload = encode_row_split(codes, scales, fmt, (R, C))
            assert len(payload) == no["bytes"], (n, len(payload), no["bytes"])
            back = dequantize_row_split(payload, fmt, (R, C), dtype=torch.float32)
            probe = np.unique(np.concatenate([np.arange(0, 64), np.arange(R - 64, R), np.linspace(0, R - 1, 64).astype(np.int64)]))
            want = (codes[probe].float() * scales[probe].float().unsqueeze(-1)).reshape(-1, C)
            if not torch.equal(back[probe], want):
                raise SystemExit("PAYLOAD ROUND TRIP FAILED %s: decode(encode(codes, scales)) != codes x scales" % n)
            dst.write(payload)
            stats[n] = {"kind": t["kind"], "bits": t["bits"], "src": t["src"], "format": fmt, "cos_vs_base": round(cs, 5), "bytes": len(payload)}
            expected_dequant[n] = (torch.from_numpy(probe), want)
            print("  %-34s %s %-4s cos vs base %.4f  %.1f MB  (%.0f s)" % (n, fmt, t["src"], cs, len(payload) / 1e6, time.time() - t0), flush=True)
            del codes, scales, payload, back
    part_dir, _ = B.parse_container(part)
    for o in part_dir["objects"]:
        if "offset" in o:
            align = 1 if o.get("kind") == "resource" else B.OBJ_ALIGN
            assert o["offset"] % align == 0, o["name"]
    assert part.stat().st_size == total, (part.stat().st_size, total)
    fm: dict[str, int] = {}
    for o in part_dir["objects"]:
        if o.get("kind") == "tensor":
            fm[o["format"]] = fm.get(o["format"], 0) + 1
    print("formats:", fm, "; dropped objects:", sorted(dropped) or "none", flush=True)
    for dn in dropped:
        assert all(o["name"] != dn for o in part_dir["objects"]), dn
    part.rename(out)
    prov = {"tool": "tools/convert/qwen3_8_27b/mixed_overlay.py", "tool_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "base": {"path": str(base), "size": base_total}, "out": {"path": str(out), "size": total}, "gateup_plan": args.gateup, "codes_dir": args.codes_dir, "head_bits": args.head, "dropped_objects": sorted(dropped),
            "law": "gate_up codes: GPTQ (calibrated rounding, tools/eval/kld27/gptq_gateup.py) or round-to-nearest mse from BF16; head: BF16 -> round-to-nearest mse through the base's keep-set; everything else byte-copied",
            "seconds": round(time.time() - t0, 1), "tensors": stats}
    with open(str(out) + ".provenance.json", "w") as f:
        json.dump(prov, f, indent=1)
    print("wrote %s (%.3f GB) in %.0f s; provenance %s.provenance.json" % (out, total / 1e9, time.time() - t0, out), flush=True)
    print("NEXT (hard stop if either fails): /home/alice/.venv/bin/python -m tools.artifact.payload_census %s ; then a bare boot + the greedy / route checks" % out, flush=True)
    return 0


def selftest() -> int:
    bad = 0

    def chk(ok, msg):
        nonlocal bad
        print(("  PASS  " if ok else "  FAIL  ") + msg)
        bad += 0 if ok else 1

    p = parse_plan("0-2=3:gptq,5=4:rtn,60-63=4:gptq")
    chk(p == {0: (3, "gptq"), 1: (3, "gptq"), 2: (3, "gptq"), 5: (4, "rtn"), 60: (4, "gptq"), 61: (4, "gptq"), 62: (4, "gptq"), 63: (4, "gptq")}, "plan parser: ranges, single layers, both sources")
    try:
        parse_plan("0-3=3:gptq,3=4:rtn")
        chk(False, "a layer named twice must be refused")
    except SystemExit:
        chk(True, "a layer named twice is refused")
    try:
        parse_plan("0=5:rtn")
        chk(False, "5-bit gate_up must be refused")
    except SystemExit:
        chk(True, "5-bit gate_up is refused (no such gate_up route)")
    s5_like = [{"name": "text/output_head", "format": "MXFP4V2"}, {"name": "text/output_head/input_scale_divisor", "format": "FP32"}]
    broken = [{"name": "text/output_head", "format": "Q5G64_F16S"}, {"name": "text/output_head/input_scale_divisor", "format": "FP32"}]
    fixed = [{"name": "text/output_head", "format": "Q5G64_F16S"}]
    native_no_div = [{"name": "text/output_head", "format": "MXFP4V2"}]
    chk(door_contract(s5_like) == [], "door contract: S5's own head (MXFP4V2 + divisor) is consistent")
    chk(len(door_contract(broken)) == 1, "door contract RED: Q5 head with the divisor left behind (the file that failed to boot)")
    chk(door_contract(fixed) == [], "door contract: Q5 head without the divisor is consistent")
    chk(len(door_contract(native_no_div)) == 1, "door contract RED: native head whose divisor was dropped")
    chk(payload_bytes(3, (GATE_ROWS, GATE_COLS)) == 72417280, "Q3 gate_up object = 72,417,280 bytes (as in S5)")
    chk(payload_bytes(4, (GATE_ROWS, GATE_COLS)) == 94699520, "Q4 gate_up object = 94,699,520 bytes (+22.3 MB)")
    torch.manual_seed(3)
    import gptq_gateup as GQ
    w = torch.randn(256, 512) * 0.03
    for b in (3, 4, 5, 6):
        codes, scales = GQ.rtn_codes(w, b)
        pay = encode_row_split(codes, scales, FORMAT_OF_BITS[b], (256, 512))
        back = dequantize_row_split(pay, FORMAT_OF_BITS[b], (256, 512), dtype=torch.float32)
        chk(bool(torch.equal(back, (codes.float() * scales.float().unsqueeze(-1)).reshape(256, 512))), "%d-bit payload decodes to exactly codes x scales" % b)
    print("selftest: %s" % ("GREEN" if bad == 0 else "RED (%d)" % bad))
    return 0 if bad == 0 else 1


def main() -> int:
    if "--selftest" in sys.argv:
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gateup", default="")
    ap.add_argument("--codes-dir", default="")
    ap.add_argument("--head", type=int, default=0, choices=(0, 4, 5, 6), help="re-bake the output head at N bits (4 = same bytes as the MXFP4V2 head, int4 grid; 5/6 take the WMMA GEMM route on the 9070 XT: measured -4 %% decode at 5 bit)")
    ap.add_argument("--source-dir", default="", help="local BF16 shards (default: HF range requests, like mxfp4_direct_bake.py)")
    ap.add_argument("--verify-rows", type=int, default=512)
    ap.add_argument("--dry-run", action="store_true")
    return build(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
