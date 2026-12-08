from __future__ import annotations

import math
from typing import Optional
import torch

from tools.artifact.layouts import encode_row_split, row_split_geometry
from tools.artifact.numeric import Q4G64_F16S
from tools.convert.common.quantize import canonical_scale_words, pick_device


class GPTQQuantizer:

    def __init__(self, weight: torch.Tensor, group_size: int = 64, qmin: int = -8, qmax: int = 7):
        self.w = weight.detach().float()
        self.rows, self.columns = self.w.shape
        self.group_size = group_size
        self.qmin = qmin
        self.qmax = qmax
        self.h = None
        self.nsamples = 0

    def add_batch(self, x: torch.Tensor) -> None:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        flat_x = x.reshape(-1, x.shape[-1]).float()
        samples = flat_x.shape[0]
        if self.h is None:
            self.h = torch.zeros((self.columns, self.columns), dtype=torch.float32, device=self.w.device)
        self.h.addmm_(flat_x.t(), flat_x)
        self.nsamples += samples

    def quantize(
        self,
        percdamp: float = 0.01,
        blocksize: int = 128,
        allow_rtn_fallback: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.w.device
        geometry = row_split_geometry(Q4G64_F16S, (self.rows, self.columns))

        if self.h is None or self.nsamples == 0:
            if not allow_rtn_fallback:
                raise RuntimeError(
                    "GPTQQuantizer.quantize(): no Hessian accumulated (add_batch was "
                    "never called) — running now would silently produce RTN weights "
                    "under a GPTQ label (the all-Q4 artifact bug). Feed "
                    "calibration data via add_batch(), or pass allow_rtn_fallback=True "
                    "to quantize as honestly-labeled RTN."
                )

        if self.h is not None and self.nsamples > 0:
            w = self.w.clone()
            h = self.h / self.nsamples

            dead = torch.diag(h) == 0
            h[dead, dead] = 1.0

            diag_mean = torch.mean(torch.diag(h))
            damp = percdamp * diag_mean
            h.diagonal().add_(damp)

            try:
                h_inv_chol = torch.linalg.cholesky(h, upper=True)
            except Exception:
                h.diagonal().add_(0.1 * diag_mean)
                h_inv_chol = torch.linalg.cholesky(h, upper=True)

            del h
            torch.cuda.empty_cache()

            q = torch.zeros_like(w)

            for i1 in range(0, self.columns, blocksize):
                i2 = min(i1 + blocksize, self.columns)
                count = i2 - i1

                w_block = w[:, i1:i2].clone()
                err_block = torch.zeros_like(w_block)
                h_inv_block = h_inv_chol[i1:i2, i1:i2]

                for j in range(count):
                    col_idx = i1 + j
                    w_col = w_block[:, j]
                    d = h_inv_block[j, j]

                    group_start = (col_idx // self.group_size) * self.group_size
                    group_end = min(group_start + self.group_size, self.columns)
                    
                    grp_max = torch.max(torch.abs(w[:, group_start:group_end]), dim=1).values
                    raw_scale = torch.clamp(grp_max / float(self.qmax), min=2.0**-24)
                    
                    q_col = torch.clamp(torch.round(w_col / raw_scale), self.qmin, self.qmax)
                    q[:, col_idx] = q_col * raw_scale
                    
                    err = (w_col - q_col * raw_scale) / d
                    err_block[:, j] = err
                    w_block[:, j:] -= err.unsqueeze(1) * h_inv_block[j, j:].unsqueeze(0)

                if i2 < self.columns:
                    w[:, i2:] -= err_block @ h_inv_chol[i1:i2, i2:]

            del h_inv_chol, w
        else:
            q = self.w

        padded_k = geometry.k_pad
        padded_w = torch.zeros((self.rows, padded_k), dtype=torch.float32, device=device)
        padded_w[:, :self.columns] = q
        
        max_abs = torch.amax(
            torch.abs(padded_w).view(self.rows, geometry.groups_per_row, Q4G64_F16S.group_size),
            dim=2,
        )
        scale_f16, recip_f32 = canonical_scale_words(max_abs, self.qmax)
        
        scale_f32 = scale_f16.to(dtype=torch.float32, device=device).unsqueeze(2)
        quant_codes = torch.clamp(
            torch.round(padded_w.view(self.rows, geometry.groups_per_row, Q4G64_F16S.group_size) / scale_f32),
            self.qmin,
            self.qmax,
        ).to(dtype=torch.int8)

        del padded_w
        return quant_codes.cpu(), scale_f16.view(torch.float16).cpu()
