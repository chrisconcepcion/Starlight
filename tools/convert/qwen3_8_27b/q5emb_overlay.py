#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from safetensors import safe_open

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceObject,
    ResourceSpec,
    TensorObject,
    TensorSpec,
)
from tools.artifact.numeric import Q5G64_F16S
from tools.convert.qwen3_8_27b.convert_iq3 import quantize_rowsplit
from tools.artifact.layouts import encode_row_split

ROW_CHUNK = 8192


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True,
                    help="p2nvfp4_q3gateup_vision .starlight (141312-row P2 domain)")
    ap.add_argument("--dst", required=True, help="output staging path (.partial)")
    ap.add_argument("--keep", default="/media/alice/models/p2_bake_2026-09-22/p2_keep.json")
    ap.add_argument("--sourcedir-key",
                    default="/media/alice/models/a4_r2_stream/outside.safetensors:"
                            "model.language_model.embed_tokens.weight")
    args = ap.parse_args()
    t0 = time.perf_counter()

    keep_doc = json.load(open(args.keep, encoding="utf-8"))
    keep_ids: list[int] = keep_doc["kept_vocab_ids"]
    added: list[dict] = keep_doc["added_tokens"]
    first_pad: int = keep_doc["first_pad_id"]
    pruned_vocab: int = keep_doc["pruned_vocab"]
    keep_arr = np.array(keep_ids + [t["id"] for t in added], dtype=np.int64)
    assert len(keep_arr) == first_pad, (len(keep_arr), first_pad)
    assert list(keep_arr[141115:141148]) == [248044 + k for k in range(33)]
    assert pruned_vocab == 141312, pruned_vocab

    path, key = args.sourcedir_key.rsplit(":", 1)
    with safe_open(path, framework="pt") as f:
        sl = f.get_slice(key)
        rows, cols = sl.get_shape()
        assert (rows, cols) == (248320, 5120), (rows, cols)

        print("gather + Q5 quantize (source-side, single quant)...", flush=True)
        code_chunks, scale_chunks = [], []
        sample_cos = None
        for r0 in range(0, pruned_vocab, ROW_CHUNK):
            r1 = min(r0 + ROW_CHUNK, pruned_vocab)
            block = np.zeros((r1 - r0, cols), dtype=np.float32)
            if r0 < first_pad:
                g1 = min(r1, first_pad)
                src_lo = int(keep_arr[r0])
                src_hi = int(keep_arr[g1 - 1]) + 1
                span = sl[src_lo:src_hi].to(torch.float32).numpy()
                np.take(span, keep_arr[r0:g1] - src_lo, axis=0, out=block[:g1 - r0])
                del span
            x = torch.from_numpy(block)
            if sample_cos is None:
                a = x[:256].reshape(-1).double()
            qt = quantize_rowsplit(x, Q5G64_F16S)
            if sample_cos is None:
                b = (qt.codes[:256].double()
                     * qt.scales[:256].double().unsqueeze(-1)).reshape(-1)
                sample_cos = float((a @ b) / (a.norm() * b.norm() + 1e-12))
                print(f"  [token_embedding Q5G64] sample_cos={sample_cos:.6f}", flush=True)
            code_chunks.append(qt.codes)
            scale_chunks.append(qt.scales)
            del x, qt, block
        blob = bytes(encode_row_split(torch.cat(code_chunks), torch.cat(scale_chunks),
                                      Q5G64_F16S, (pruned_vocab, cols)))
        del code_chunks, scale_chunks
    print(f"  emb payload {len(blob)} bytes, elapsed {time.perf_counter()-t0:.0f}s", flush=True)

    manifest = {
        "tool": "q5emb_overlay.py",
        "law": "source-side Q5G64 single quant from BF16 safetensors, P2 keep gather (one mapping)",
        "source": args.sourcedir_key,
        "keep": args.keep,
        "base": args.src,
        "tensors": {"text/token_embedding": {
            "bytes": len(blob), "rule": "BF16-source -> P2 gather -> Q5G64_F16S",
            "sample_cos": sample_cos}},
    }

    specs: list = []
    writes: list[tuple[str, bytes]] = []
    ident = None
    with Artifact.open(args.src) as src:
        print("identity:", src.identity, flush=True)
        ident = src.identity
        for obj in src.objects:
            name = obj.name
            if name == "text/token_embedding":
                assert tuple(obj.shape) == (141312, 5120), obj.shape
                assert obj.format == "Q3G64_F16S", obj.format
                specs.append(TensorSpec(name, (141312, 5120), "Q5G64_F16S",
                                        "row-split-k128-v1"))
                writes.append((name, blob))
                continue
            if isinstance(obj, ResourceObject):
                specs.append(ResourceSpec(obj.name, obj.encoding, obj.bytes))
                writes.append((name, bytes(src.payload(name))))
                continue
            assert isinstance(obj, TensorObject)
            specs.append(TensorSpec(name, tuple(obj.shape), obj.format, obj.layout))
            writes.append((name, bytes(src.payload(name))))

    writer = ArtifactWriter(args.dst, ArtifactIdentity(ident.model_id, ident.weights_id),
                            specs)
    for i, (name, b) in enumerate(writes):
        writer.write(name, b)
        if i % 300 == 0:
            print(f"... {i}/{len(writes)}", flush=True)
    writer.finish()
    total = sum(len(b) for _, b in writes)
    print(f"FINISH {args.dst} {total/1e9:.3f} GB, elapsed {time.perf_counter()-t0:.0f}s",
          flush=True)
    manifest["out_bytes"] = total
    manifest["seconds"] = round(time.perf_counter() - t0, 1)
    with open(args.dst + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    print("manifest:", args.dst + ".manifest.json", flush=True)


if __name__ == "__main__":
    main()
