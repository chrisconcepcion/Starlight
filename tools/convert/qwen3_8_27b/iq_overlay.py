#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
_TREE = os.environ.get("KLD27_LLAMA_TREE", "/home/alice/wt-llama-dflash2").rstrip("/")
LLAMA_GGUF_PY = _TREE if _TREE.endswith("gguf-py") else _TREE + "/gguf-py"
if LLAMA_GGUF_PY not in sys.path:
    sys.path.insert(0, LLAMA_GGUF_PY)

N_LAYERS = 64
NK, NVK, HV = 16, 3, 128
ATTN_HEADS, ATTN_HD = 24, 256
IQ_BLOCK = {"IQ4_XS": 136, "IQ3_S": 110, "IQ3_XXS": 98}
BLOCK_W = 256
LAYOUT = "ggml-blocks-v1"
LAYOUT_TILED = "ggml-blocks-v1-tiled-v"
CLASSES = ("gate_up", "down", "gdn", "attn", "head")
COMPANION = {
    "attention/query_key_gate_value": "attention/input_projection/input_scale_divisor",
    "attention/output": "attention/output_projection/input_scale_divisor",
    "gdn/query_key_value_z": "gdn/input_projection/input_scale_divisor",
    "gdn/output": "gdn/output_projection/input_scale_divisor",
    "mlp/gate_up": "mlp/gate_up_projection/input_scale_divisor",
    "mlp/down": "mlp/down_projection/input_scale_divisor",
}


def is_full_attention(layer: int) -> bool:
    return layer % 4 == 3


def iq_object_bytes(fmt: str, shape) -> int:
    rows, cols = shape
    if fmt not in IQ_BLOCK or cols % BLOCK_W != 0:
        raise ValueError("not an IQ object: %s %s" % (fmt, shape))
    return rows * (cols // BLOCK_W) * IQ_BLOCK[fmt]


def v_chunk_gather() -> np.ndarray:
    idx = np.empty(NK * NVK, dtype=np.int64)
    for k in range(NK):
        for v in range(NVK):
            idx[k * NVK + v] = v * NK + k
    return idx


def gather_v_rows(rows_u8: np.ndarray) -> np.ndarray:
    n, rb = rows_u8.shape
    assert n == NK * NVK * HV, n
    return rows_u8.reshape(NK * NVK, HV, rb)[v_chunk_gather()].reshape(n, rb)


def attn_qgate_split(attn_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, rb = attn_q.shape
    assert n == ATTN_HEADS * 2 * ATTN_HD, n
    heads = attn_q.reshape(ATTN_HEADS, 2, ATTN_HD, rb)
    return heads[:, 0].reshape(ATTN_HEADS * ATTN_HD, rb), heads[:, 1].reshape(ATTN_HEADS * ATTN_HD, rb)


def parse_layers(spec: str) -> set[int]:
    if not spec:
        return set(range(N_LAYERS))
    out: set[int] = set()
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    bad = [x for x in out if not 0 <= x < N_LAYERS]
    if bad:
        raise SystemExit("iq_overlay: layers out of range: %s" % sorted(bad))
    return out


class Recipe:

    def __init__(self, paths):
        import gguf

        self.gguf = gguf
        self.readers = [gguf.GGUFReader(p, "r") for p in paths]
        self.tensors: dict[str, tuple[int, object]] = {}
        for i, rd in enumerate(self.readers):
            for t in rd.tensors:
                self.tensors.setdefault(t.name, (i, t))

    def iq_type(self, name: str):
        e = self.tensors.get(name)
        if e is None:
            return None
        n = e[1].tensor_type.name
        return n if n in IQ_BLOCK else None

    def rows(self, name: str, n_rows: int, k: int) -> np.ndarray:
        t = self.tensors[name][1]
        arr = np.asarray(t.data)
        tn = t.tensor_type.name
        arr = arr.reshape(arr.shape[0], -1) if arr.ndim != 2 else arr
        want = (n_rows, (k // BLOCK_W) * IQ_BLOCK[tn])
        if arr.dtype != np.uint8 or tuple(arr.shape) != want:
            raise SystemExit("iq_overlay: %s is %s %s, expected uint8 %s (%s)" % (name, arr.dtype, tuple(arr.shape), want, tn))
        return arr

    def dequant(self, rows_u8: np.ndarray, fmt: str) -> np.ndarray:
        qt = getattr(self.gguf.GGMLQuantizationType, fmt)
        return self.gguf.quants.dequantize(np.ascontiguousarray(rows_u8), qt).reshape(rows_u8.shape[0], -1)


def plan_objects(recipe: Recipe, directory: dict, classes: set[str], layers: set[int]) -> tuple[list[dict], list[str]]:
    by_name = {o["name"]: o for o in directory["objects"]}
    plan: list[dict] = []
    notes: list[str] = []

    def want(name: str, shape, parts, kind: str, layer: int, tiled: bool = False) -> None:
        o = by_name.get(name)
        if o is None or o.get("kind") != "tensor" or tuple(o["shape"]) != tuple(shape):
            raise SystemExit("iq_overlay: base has no %s of shape %s" % (name, tuple(shape)))
        types = {recipe.iq_type(p) for p in parts}
        if None in types or len(types) != 1:
            notes.append("kept %-52s (recipe types: %s)" % (name, sorted(str(recipe.tensors[p][1].tensor_type.name) if p in recipe.tensors else "absent" for p in parts)))
            return
        plan.append({"name": name, "kind": kind, "layer": layer, "shape": tuple(shape), "fmt": types.pop(), "tiled": tiled, "parts": list(parts)})

    for L in sorted(layers):
        p = "text/layers/%d/" % L
        b = "blk.%d." % L
        if "gate_up" in classes:
            want(p + "mlp/gate_up", (34816, 5120), [b + "ffn_gate.weight", b + "ffn_up.weight"], "gate_up", L)
        if "down" in classes:
            want(p + "mlp/down", (5120, 17408), [b + "ffn_down.weight"], "down", L)
        if is_full_attention(L):
            if "attn" in classes:
                want(p + "attention/query_key_gate_value", (14336, 5120), [b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"], "attn_in", L)
                want(p + "attention/output", (5120, 6144), [b + "attn_output.weight"], "attn_out", L)
        elif "gdn" in classes:
            want(p + "gdn/query_key_value_z", (16384, 5120), [b + "attn_qkv.weight", b + "attn_gate.weight"], "gdn_in", L)
            want(p + "gdn/output", (5120, 6144), [b + "ssm_out.weight"], "gdn_out", L, tiled=True)
    if "head" in classes:
        want("text/output_head", (141312, 5120), ["output.weight"], "head", -1)
    return plan, notes


def assemble(recipe: Recipe, item: dict, keep_arr) -> np.ndarray:
    R, K = item["shape"]
    kind = item["kind"]
    g = lambda name, n: recipe.rows(name, n, K)
    parts = item["parts"]
    if kind in ("down", "attn_out", "gdn_out"):
        out = g(parts[0], R)
    elif kind == "gate_up":
        out = np.concatenate([g(parts[0], R // 2), g(parts[1], R // 2)], axis=0)
    elif kind == "gdn_in":
        qkv = g(parts[0], 10240)
        z = g(parts[1], 6144)
        out = np.concatenate([qkv[:4096], gather_v_rows(qkv[4096:]), gather_v_rows(z)], axis=0)
    elif kind == "attn_in":
        q, gate = attn_qgate_split(g(parts[0], 12288))
        out = np.concatenate([q, g(parts[1], 1024), gate, g(parts[2], 1024)], axis=0)
    elif kind == "head":
        full = recipe.rows(parts[0], 248320, K)
        out = np.zeros((R, full.shape[1]), dtype=np.uint8)
        out[: len(keep_arr)] = full[keep_arr]
    else:
        raise AssertionError(kind)
    assert out.shape == (R, (K // BLOCK_W) * IQ_BLOCK[item["fmt"]]), (item["name"], out.shape)
    return np.ascontiguousarray(out)


def probe_ranges(item: dict) -> list[tuple[int, int]]:
    R = item.get("valid_rows", item["shape"][0])
    k = item["kind"]
    if k == "gate_up":
        r = [(0, 48), (17408, 17456), (R - 48, R)]
    elif k == "gdn_in":
        r = [(0, 48), (4096, 4144), (10240, 10288), (R - 48, R)]
    elif k == "attn_in":
        r = [(0, 48), (6144, 6192), (7168, 7216), (13312, 13360), (R - 48, R)]
    elif k == "head":
        r = [(0, 48), (70000, 70048), (R - 48, R)]
    else:
        r = [(0, 48), (R // 2, R // 2 + 48), (R - 48, R)]
    return r


def base_rows(B, o: dict, pay: bytes, lo: int, hi: int):
    import torch

    R, C = o["shape"]
    f = o["format"]
    if f == "MXFP4V2":
        return B.decode_payload_v2(pay, R, C, slice(lo, hi))
    if f == "Q3G64_F16S":
        return B.decode_q3_payload(pay, (R, C))[lo:hi]
    if f == "NVFP4":
        return B.decode_nvfp4_rows(pay, R, C, hi - lo, row_ids=range(lo, hi))
    from tools.artifact.layouts import dequantize_row_split

    return dequantize_row_split(pay, f, (R, C), dtype=torch.float32)[lo:hi]


def mapping_proof(B, recipe: Recipe, item: dict, payload: np.ndarray, base_obj: dict, base_pay: bytes, threshold: float) -> float:
    import torch

    R, K = item["shape"]
    cs_all = []
    for lo, hi in probe_ranges(item):
        new = torch.from_numpy(recipe.dequant(payload[lo:hi], item["fmt"]))
        old = base_rows(B, base_obj, base_pay, lo, hi)
        if item["tiled"]:
            old = old.reshape(old.shape[0], NK, NVK, HV).permute(0, 2, 1, 3).reshape(old.shape[0], K)
        cs = B.cosine(new, old)
        cs_all.append(cs)
        if cs < threshold:
            raise SystemExit("MAPPING PROOF FAILED %s rows %d..%d: cos(IQ rows, base rows) = %.4f < %.2f" % (item["name"], lo, hi, cs, threshold))
    return min(cs_all)


def door_violations(objects: list[dict]) -> list[str]:
    by = {o["name"]: o for o in objects}
    out = []
    for o in objects:
        n = o["name"]
        if o.get("kind") != "tensor":
            continue
        iq = o.get("format") in IQ_BLOCK
        if n == "text/output_head":
            has_div = (n + "/input_scale_divisor") in by
            native = o.get("format") in ("NVFP4", "MXFP4", "MXFP4V2")
            if native != has_div:
                out.append("%s is %s but its input_scale_divisor %s" % (n, o.get("format"), "is missing" if native else "is still there"))
        if iq:
            for obj, comp in COMPANION.items():
                if n.endswith("/" + obj) and (n[: -len(obj)] + comp) in by:
                    out.append("%s is %s but %s is still there (unconsumed -> the binder refuses)" % (n, o["format"], n[: -len(obj)] + comp))
    return out


def build(args) -> int:
    import torch

    from tools.convert.qwen3_8_27b import mxfp4_direct_bake as B

    base, out = Path(args.base), Path(args.out)
    directory, poff = B.parse_container(base)
    recipe = Recipe(args.gguf)
    classes = {c.strip() for c in args.classes.split(",") if c.strip()}
    if not classes <= set(CLASSES):
        raise SystemExit("iq_overlay: unknown class in --classes (%s)" % ",".join(sorted(classes - set(CLASSES))))
    plan, notes = plan_objects(recipe, directory, classes, parse_layers(args.layers))
    if not plan:
        raise SystemExit("iq_overlay: nothing to replace (the recipe holds no IQ tensor for the chosen classes/layers)")
    targets = {t["name"]: t for t in plan}

    new_dir = json.loads(json.dumps(directory))
    dropped: set[str] = set()
    for t in plan:
        n = t["name"]
        if n == "text/output_head":
            dropped.add("text/output_head/input_scale_divisor")
            continue
        for obj, comp in COMPANION.items():
            if n.endswith("/" + obj):
                dropped.add(n[: -len(obj)] + comp)
    new_dir["objects"] = [o for o in new_dir["objects"] if o["name"] not in dropped]
    for no in new_dir["objects"]:
        t = targets.get(no["name"])
        if t:
            no["format"] = t["fmt"]
            no["layout"] = LAYOUT_TILED if t["tiled"] else LAYOUT
            no["bytes"] = iq_object_bytes(t["fmt"], no["shape"])
    bad = door_violations(new_dir["objects"])
    if bad:
        raise SystemExit("iq_overlay: the new directory breaks the loader's door contract: " + "; ".join(bad))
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
    by_fmt: dict[str, int] = {}
    for t in plan:
        by_fmt[t["fmt"]] = by_fmt.get(t["fmt"], 0) + 1
    print("base %s (%d bytes)\noutput %d bytes (%+.3f GB); %d object(s) replaced %s; %d dropped companion object(s)" % (base, base_total, total, (total - base_total) / 1e9, len(plan), by_fmt, len(dropped)))
    for note in notes[:8]:
        print("  " + note)
    if len(notes) > 8:
        print("  ... %d more kept objects" % (len(notes) - 8))
    if args.dry_run:
        return 0
    st = os.statvfs(out.parent)
    free = st.f_bavail * st.f_frsize
    if free < total + (2 << 30):
        raise SystemExit("not enough free space for output + 2 GiB margin (disk law: df first)")

    keep_arr = B.load_keep_arr(base, directory, poff) if "text/output_head" in targets else None
    if keep_arr is not None:
        targets["text/output_head"]["valid_rows"] = int(len(keep_arr))
    part = Path(str(out) + ".partial")
    mm = np.memmap(base, dtype=np.uint8, mode="r")
    old_by_name = {o["name"]: o for o in directory["objects"]}
    seen_kinds: set[str] = set()
    for t in plan:
        if t["kind"] in seen_kinds:
            continue
        seen_kinds.add(t["kind"])
        o = old_by_name[t["name"]]
        payload = assemble(recipe, t, keep_arr)
        cs = mapping_proof(B, recipe, t, payload, o, bytes(mm[poff + o["offset"]: poff + o["offset"] + o["bytes"]]), args.proof_cos)
        print("  preflight %-8s %-52s %-8s min cos %.4f" % (t["kind"], t["name"], t["fmt"], cs), flush=True)
        del payload
    stats: dict[str, dict] = {}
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
            payload = assemble(recipe, t, keep_arr)
            base_pay = bytes(mm[poff + o["offset"]: poff + o["offset"] + o["bytes"]])
            cs = mapping_proof(B, recipe, t, payload, o, base_pay, args.proof_cos)
            del base_pay
            raw = payload.tobytes()
            assert len(raw) == no["bytes"], (n, len(raw), no["bytes"])
            dst.write(raw)
            stats[n] = {"fmt": t["fmt"], "tiled": t["tiled"], "cos_min_vs_base": round(cs, 4), "bytes": len(raw), "md5_16": hashlib.md5(raw).hexdigest()[:16]}
            if len(stats) % 16 == 1:
                print("  %-52s %-8s min cos %.4f  %.1f MB  (%.0f s, %d/%d)" % (n, t["fmt"], cs, len(raw) / 1e6, time.time() - t0, len(stats), len(plan)), flush=True)
            del payload, raw

    part_dir, p_off2 = B.parse_container(part)
    for o in part_dir["objects"]:
        if "offset" in o:
            align = 1 if o.get("kind") == "resource" else B.OBJ_ALIGN
            assert o["offset"] % align == 0, o["name"]
    assert part.stat().st_size == total, (part.stat().st_size, total)
    pm = np.memmap(part, dtype=np.uint8, mode="r")
    for o in part_dir["objects"]:
        n = o["name"]
        if n in targets:
            raw = bytes(pm[p_off2 + o["offset"]: p_off2 + o["offset"] + o["bytes"]])
            if hashlib.md5(raw).hexdigest()[:16] != stats[n]["md5_16"] or o["format"] != targets[n]["fmt"]:
                raise SystemExit("BYTE PROOF FAILED %s: the finished file differs from what was written" % n)
    for dn in dropped:
        assert all(o["name"] != dn for o in part_dir["objects"]), dn
    fm: dict[str, int] = {}
    for o in part_dir["objects"]:
        if o.get("kind") == "tensor":
            fm[o["format"]] = fm.get(o["format"], 0) + 1
    print("formats:", fm, flush=True)
    del pm
    part.rename(out)
    prov = {"tool": "tools/convert/qwen3_8_27b/iq_overlay.py", "tool_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
            "base": {"path": str(base), "size": base_total}, "out": {"path": str(out), "size": total}, "recipe_gguf": [str(p) for p in args.gguf],
            "classes": sorted(classes), "layers": args.layers or "all", "replaced": len(plan), "formats_replaced": by_fmt, "dropped_objects": len(dropped),
            "law": "IQ blocks are copied verbatim from the recipe GGUF through lossless row mappings; the GDN output keeps GGUF column order (layout ggml-blocks-v1-tiled-v)",
            "seconds": round(time.time() - t0, 1), "tensors": stats}
    with open(str(out) + ".provenance.json", "w") as f:
        json.dump(prov, f, indent=1)
    print("wrote %s (%.3f GB) in %.0f s; provenance %s.provenance.json" % (out, total / 1e9, time.time() - t0, out), flush=True)
    return 0


def selftest() -> int:
    bad = 0

    def chk(ok, msg):
        nonlocal bad
        print(("  PASS  " if ok else "  FAIL  ") + msg)
        bad += 0 if ok else 1

    ids = np.arange(NK * NVK * HV, dtype=np.int64).reshape(NK, NVK, HV)
    gguf_order = ids.transpose(1, 0, 2).reshape(-1)
    back = gather_v_rows(gguf_order.reshape(-1, 1)).reshape(-1)
    chk(bool((back == np.arange(NK * NVK * HV)).all()), "v/z row gather undoes the converter reorder (all 6144 rows back in engine order)")
    wrong = gguf_order.reshape(NK * NVK, HV)[np.arange(NK * NVK)].reshape(-1)
    chk(not bool((wrong == np.arange(NK * NVK * HV)).all()), "RED fixture: skipping the gather leaves rows in the wrong order")
    aq = np.arange(ATTN_HEADS * 2 * ATTN_HD, dtype=np.int64).reshape(-1, 1)
    q, gate = attn_qgate_split(aq)
    h = 5
    chk(int(q[h * ATTN_HD, 0]) == 512 * h and int(gate[h * ATTN_HD, 0]) == 512 * h + 256 and int(q[-1, 0]) == 512 * 23 + 255 and int(gate[-1, 0]) == 512 * 23 + 511,
        "attn_q per-head [q|gate] split: q_h = rows 512h.., gate_h = rows 512h+256..")
    blocked_q = aq[:6144]
    chk(not np.array_equal(blocked_q, q), "RED fixture: taking q as the first 6144 rows (blocked layout) gives different rows")
    chk(iq_object_bytes("IQ4_XS", (34816, 5120)) == 94699520, "IQ4_XS gate_up object = 94,699,520 bytes")
    chk(iq_object_bytes("IQ3_S", (34816, 5120)) == 76595200, "IQ3_S gate_up object = 76,595,200 bytes")
    chk(iq_object_bytes("IQ3_XXS", (34816, 5120)) == 68239360, "IQ3_XXS gate_up object = 68,239,360 bytes")
    chk(iq_object_bytes("IQ3_S", (5120, 17408)) == 38297600, "IQ3_S down object = 38,297,600 bytes")
    try:
        iq_object_bytes("IQ3_S", (5120, 6000))
        chk(False, "K not a multiple of 256 must be refused")
    except ValueError:
        chk(True, "K not a multiple of 256 is refused")
    ok_dir = [{"name": "text/layers/3/mlp/down", "kind": "tensor", "format": "IQ3_S"}, {"name": "text/output_head", "kind": "tensor", "format": "IQ4_XS"}]
    left = ok_dir + [{"name": "text/layers/3/mlp/down_projection/input_scale_divisor", "kind": "tensor", "format": "FP32"}]
    head_left = ok_dir + [{"name": "text/output_head/input_scale_divisor", "kind": "tensor", "format": "FP32"}]
    native_no_div = [{"name": "text/output_head", "kind": "tensor", "format": "MXFP4V2"}]
    chk(door_violations(ok_dir) == [], "door contract: IQ objects without companions are consistent")
    chk(len(door_violations(left)) == 1, "door contract RED: IQ down with its divisor left behind")
    chk(len(door_violations(head_left)) == 1, "door contract RED: IQ head with its divisor left behind")
    chk(len(door_violations(native_no_div)) == 1, "door contract RED: native head whose divisor was dropped")
    chk(parse_layers("0-3,7") == {0, 1, 2, 3, 7}, "layer list parser")
    try:
        import gguf

        for fmt in IQ_BLOCK:
            z = gguf.quants.dequantize(np.zeros((2, IQ_BLOCK[fmt]), dtype=np.uint8), getattr(gguf.GGMLQuantizationType, fmt))
            chk(not np.any(z), "all-zero %s block dequantizes to exactly zero (the head's pad rows)" % fmt)
    except ImportError:
        chk(False, "gguf-py not importable (set KLD27_LLAMA_TREE)")
    print("selftest: %s" % ("GREEN" if bad == 0 else "RED (%d)" % bad))
    return 0 if bad == 0 else 1


def main() -> int:
    if "--selftest" in sys.argv:
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gguf", action="append", required=True, help="recipe GGUF (repeat: the first file holding an IQ tensor for an object wins)")
    ap.add_argument("--classes", default=",".join(CLASSES))
    ap.add_argument("--layers", default="")
    ap.add_argument("--proof-cos", type=float, default=0.90)
    ap.add_argument("--dry-run", action="store_true")
    return build(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
