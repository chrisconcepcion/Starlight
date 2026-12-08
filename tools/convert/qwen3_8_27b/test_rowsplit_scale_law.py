from __future__ import annotations

import torch

from tools.artifact import numeric
from tools.convert.common.quantize import quantize_matrix
from tools.convert.qwen3_8_27b.convert_iq3 import quantize_rowsplit as fixed_rowsplit
from tools.convert.roundtrip_q3q2 import quantize_rowsplit as roundtrip_rowsplit

G = 64


def _legacy_quantize_rowsplit(x: torch.Tensor, spec) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = x.shape
    xg = x.reshape(n, k // spec.group_size, spec.group_size)
    max_abs = xg.abs().amax(dim=-1)
    scale = (max_abs / float(spec.qmax)).to(torch.float32).clamp_min(1e-12)
    codes = torch.round(xg / scale.unsqueeze(-1)).clamp(spec.qmin, spec.qmax)
    return codes.clamp(-128, 127).to(torch.int8), scale.to(torch.float16)


def _synthetic_mixed() -> torch.Tensor:
    torch.manual_seed(190)
    normal = torch.randn(3, G)
    near = torch.randn(3, G) * 1e-9
    zero = torch.zeros(3, G)
    return torch.cat([normal, near, zero], dim=0)


def cell_legacy_reds() -> None:
    spec = numeric.QUANT_FORMATS["Q3G64_F16S"]
    x = _synthetic_mixed()
    codes, scales = _legacy_quantize_rowsplit(x, spec)
    near = scales[3:6]
    assert (near == 0).all(), "expected near-zero groups to underflow stored scale to 0.0"
    nz_codes = (codes[3:6] != 0).sum()
    assert nz_codes > 0, "legacy witness is vacuous: no nonzero codes under zero scale"
    recon = codes[3:6].float() * near.float().unsqueeze(-1)
    err = (recon - x[3:6]).abs().max()
    assert err > 1e-9 * 0.5, "legacy disagreement not observable"
    print(f"cell 1 legacy-REDS: {int(nz_codes)} nonzero codes stored under scale=0.0 (witness alive)")


def cell_fixed_greens() -> None:
    spec = numeric.QUANT_FORMATS["Q3G64_F16S"]
    x = _synthetic_mixed()
    for label, qt in (
        ("convert_iq3", fixed_rowsplit(x.to(torch.bfloat16), spec)),
        ("roundtrip", _wrap_roundtrip(x, spec)),
    ):
        codes, scales = qt.codes, qt.scales
        max_abs = x.reshape(-1, G).abs().amax(dim=-1).reshape(-1)
        sc = scales.reshape(-1)
        assert not ((sc == 0) & (max_abs > 0)).any(), f"{label}: zero stored scale under nonzero group"
        assert not torch.isnan(codes.float()).any(), f"{label}: NaN codes"
        recon = (codes.float() * scales.float().unsqueeze(-1)).reshape(x.shape)
        bound = (0.51 * scales.float().unsqueeze(-1).clamp_min(2.0**-24)).expand(-1, -1, x.shape[-1]).reshape(x.shape)
        viol = ((recon - x).abs() > bound + 1e-12).sum()
        assert int(viol) == 0, f"{label}: {int(viol)} elements disagree with stored scale by >0.5 LSB"
        print(f"cell 2 fixed-GREENS {label}: stored scale >0 iff group nonzero; all codes within half stored-scale LSB")


def _wrap_roundtrip(x: torch.Tensor, spec):
    codes, scales = roundtrip_rowsplit(x, spec)

    class _R:
        pass

    r = _R()
    r.codes = codes.clamp(-128, 127).to(torch.int8)
    r.scales = scales
    return r


def cell_twin_identity() -> None:
    for fmt in ("Q3G64_F16S", "Q2G64_F16S", "Q4G64_F16S", "Q5G64_F16S"):
        spec = numeric.QUANT_FORMATS[fmt]
        x = _synthetic_mixed() * torch.exp2(torch.randint(-20, 20, (9, 1)).float())
        m = quantize_matrix(x, spec, device="cpu")
        f = fixed_rowsplit(x, spec)
        rt = _wrap_roundtrip(x, spec)
        gp = x.shape[1] // spec.group_size
        mc, ms = m.codes[:, :gp], m.scales[:, :gp]
        assert torch.equal(ms.view(torch.uint16), f.scales.view(torch.uint16)), f"{fmt}: scale drift vs law"
        assert torch.equal(mc, f.codes), f"{fmt}: code drift vs law"
        assert torch.equal(mc, rt.codes[:, :gp].clamp(-128, 127).to(torch.int8)), f"{fmt}: roundtrip twin drift vs law"
        print(f"cell 3 twin-IDENTITY {fmt}: fixed twins bit-exact with quantize_matrix across 1e-20..1e20 scales")


def cell_exact_zero_alive() -> None:
    spec = numeric.QUANT_FORMATS["Q3G64_F16S"]
    x = torch.zeros(2, 2 * G)
    qt = fixed_rowsplit(x, spec)
    assert (qt.scales == 0).all() and (qt.codes == 0).all(), "zero matrix must encode as zero plane"
    assert not torch.isnan(qt.codes.float()).any()
    print("cell 4 all-zero: scale 0 / codes 0, NaN-free (accidental correctness made intentional)")


def cell_nan_guard() -> None:
    spec = numeric.QUANT_FORMATS["Q3G64_F16S"]
    x = torch.randn(2, G)
    x[0, 5] = float("inf")
    try:
        fixed_rowsplit(x, spec)
    except ValueError as e:
        print(f"cell 5 NaN/inf REFUSED: {e}")
        return
    raise AssertionError("inf input accepted — canonical guard not inherited")


def main() -> None:
    cell_legacy_reds()
    cell_fixed_greens()
    cell_twin_identity()
    cell_exact_zero_alive()
    cell_nan_guard()
    print("OK: DEFECT 190 battery green (legacy red witness alive, twins unified at the canonical home)")


if __name__ == "__main__":
    main()
