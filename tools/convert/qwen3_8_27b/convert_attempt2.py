import sys, time
from pathlib import Path
import torch
from tools.artifact.container import Artifact, ArtifactIdentity, ArtifactWriter, ResourceSpec, TensorSpec, TensorObject
from tools.artifact.layouts import dequantize_row_split, encode_row_split
from tools.convert.common.gptq import GPTQQuantizer

def is_selective_attempt2(name: str, fmt: str) -> bool:
    if not name.startswith("text/layers/") or fmt != "Q5G64_F16S":
        return False
    parts = name.split("/")
    layer_idx = int(parts[2])
    mat_type = "/".join(parts[3:])
    if layer_idx in (0, 1, 2, 3, 60, 61, 62, 63):
        return False
    if mat_type == "gdn/value_z":
        return True
    return False

src_path = Path("/media/alice/models/qwen3_8_27b.ninfer")
dst_path = Path("/media/alice/models/qwen3_8_27b_selective_attempt2.ninfer")

with Artifact(src_path) as src_art:
    identity = src_art.identity
    new_specs = []
    target_names = set()
    for obj in src_art.objects:
        if isinstance(obj, TensorObject):
            should_convert = is_selective_attempt2(obj.name, obj.format)
            if should_convert:
                target_names.add(obj.name)
            fmt = "Q4G64_F16S" if should_convert else obj.format
            new_specs.append(TensorSpec(name=obj.name, shape=obj.shape, format=fmt, layout=obj.layout))
        else:
            new_specs.append(ResourceSpec(name=obj.name, encoding=obj.encoding, bytes=obj.bytes))

    print(f"Attempt 2 targets: {len(target_names)}")
    new_identity = ArtifactIdentity(model_id=identity.model_id, weights_id=identity.weights_id)
    t0 = time.time()
    with ArtifactWriter(dst_path, new_identity, new_specs) as writer:
        for i, obj in enumerate(src_art.objects):
            raw = bytes(src_art.payload(obj.name))
            if isinstance(obj, TensorObject) and obj.name in target_names:
                with torch.no_grad():
                    w = dequantize_row_split(raw, obj.format, obj.shape, device="cuda")
                    gptq = GPTQQuantizer(w)
                    codes, scales = gptq.quantize()
                    encoded = encode_row_split(codes, scales, "Q4G64_F16S", obj.shape)
                    del w, gptq, codes, scales
                    torch.cuda.empty_cache()
                writer.write(obj.name, encoded)
            else:
                writer.write(obj.name, raw)
    print(f"Done in {time.time() - t0:.1f}s")
