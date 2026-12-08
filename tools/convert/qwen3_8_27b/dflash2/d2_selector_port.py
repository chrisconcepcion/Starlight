#!/usr/bin/env python3
import sys

D2 = "/home/alice/ninfer/worktrees/"
REF = D2 + "/tools/convert/qwen3_8_27b/dflash2"
sys.path.insert(0, REF)
sys.path.insert(0, D2)

import numpy as np
import torch

import d2_engine_oracle as o

H, BS, LANES, TOPK, RANK = 5120, 8, 2, 16, 256
ANCHORS = (1441, 1941)


def main():
    rows = o.rows_torch(o.MANIFEST, {"selector_hidden.weight", "selector_predecessor.weight",
                                     "selector_successor.weight"})
    sel_hidden = rows["selector_hidden.weight"]
    pred = rows["selector_predecessor.weight"]
    succ = rows["selector_successor.weight"]
    print("selector:", sel_hidden.shape, pred.shape, succ.shape)

    head = torch.load("/tmp/d2_output_head_fp16.pt")
    eng_final = o.read_bf16("/tmp/d2cold_stage.r0.final").reshape(16, H).t().contiguous()
    vlog = (head.float() @ eng_final.float()).float()

    gate = (sel_hidden @ eng_final.float()).float()

    drafts = []
    for b in range(LANES):
        cand = torch.zeros(TOPK, 16, dtype=torch.long)
        unary = torch.zeros(TOPK, 16)
        scores = torch.zeros(TOPK, TOPK, 16)
        for col in range(16):
            v, i = torch.topk(vlog[:, col], TOPK)
            cand[:, col], unary[:, col] = i, v
        predecessor = 0
        picked = []
        for i in range(1, BS):
            col = b * BS + i
            nxt = succ[cand[:, col]]
            if i == 1:
                prv = pred[torch.tensor([ANCHORS[b]])]
            else:
                prv = pred[cand[:, col - 1]]
            g = gate[:, col].float()
            S = (nxt.float() * g.unsqueeze(0)) @ prv.float().T + unary[:, col:col + 1]
            if i == 1:
                S = S[0:1, :].expand(TOPK, TOPK)
            row = S[predecessor]
            best = int(torch.argmax(row))
            predecessor = best
            picked.append(int(cand[best, col]))
        drafts.append(picked)
        print(f"lane {b}: walk drafts = {picked}")

    want = ([220, 11, 430, 274, 198], [11, 17, 220, 11, 378])
    ok0 = drafts[0][:5] == want[0]
    ok1 = drafts[1][:5] == want[1]
    print(f"replication: lane0 {'MATCH' if ok0 else 'MISMATCH'} (engine {want[0]}), "
          f"lane1 {'MATCH' if ok1 else 'MISMATCH'} (engine {want[1]})")


if __name__ == "__main__":
    main()
