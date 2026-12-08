#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np, torch
from tools.artifact.container import (Artifact, ArtifactIdentity, ArtifactWriter,
                                      ResourceSpec, TensorObject, TensorSpec)
from tools.artifact.numeric import QUANT_FORMATS

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--weights-id", default="NEW groupwise-user-recipe-mtpcal-src@017b9c7a")
    ap.add_argument("--scale", default="/home/alice/ninfer/logs/mtp_gamma_scale.npy")
    args = ap.parse_args()
    scale = torch.from_numpy(np.load(args.scale).astype(np.float32))
    NAME = "mtp/hidden_norm"
    with Artifact.open(args.src) as src:
        obj = src.find(NAME)
        assert tuple(obj.shape) == (5120,), tuple(obj.shape)
        gamma = torch.frombuffer(bytearray(src.payload(obj)), dtype=torch.uint16).view(torch.float16).to(torch.float32)
        gamma_new = (gamma * scale).to(torch.float16)
        blob = bytes(gamma_new.view(torch.uint16).numpy().tobytes())
        assert len(blob) == obj.bytes, (len(blob), obj.bytes)
        specs = []
        for o in src.objects:
            if isinstance(o, TensorObject):
                specs.append(TensorSpec(name=o.name, shape=tuple(o.shape), format=o.format, layout=o.layout))
            else:
                specs.append(ResourceSpec(name=o.name, encoding=o.encoding, bytes=o.bytes))
        writer = ArtifactWriter(args.dst, ArtifactIdentity(src.identity.model_id, args.weights_id), specs)
        manifest = {"tool": "mtpnorm_overlay.py", "weights_id": args.weights_id, "tensors": {}}
        try:
            for o in src.objects:
                if o.name == NAME:
                    writer.write(o.name, blob)
                    manifest["tensors"][o.name] = {"method": "gamma-recal", "scale_median": float(np.median(scale))}
                    print(f"  MTPCAL {o.name} gamma*scale written", flush=True)
                else:
                    writer.write(o.name, bytes(src.payload(o.name)))
        finally:
            Path(args.dst + ".manifest.json").write_text(json.dumps(manifest, indent=1))
    print("done")

if __name__ == "__main__":
    main()
