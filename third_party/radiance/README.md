# third_party/radiance — vendored subset of the Radiance kernel library (libr4d)

Source: Radiance (https://github.com/StillDeadcode/radiance), Apache-2.0.
Vendored on 2026-10-14 from the upstream source archive `radiance-main.zip`
(the archive carries no git metadata, so no source commit hash is recorded here).
Licence and attribution: `LICENSE` and `NOTICE` in this directory (unmodified).

Used for: the QSA sparse-attention indexer kernels and the chunk-parallel GDN prefill kernels,
called from the Flash-Next HIP port (`tools/port/flash_hip/`) behind run-time switches.

## What is vendored, and why exactly these files

Only the units and headers the port needs; the include closure is complete — nothing else
compiles against anything outside this directory.

| path | what it is |
|---|---|
| `libr4d/r4d_qsa_block_key_bf16.hip` | QSA indexer: per-4-token block key (f32-mean → bf16 → RMSNorm → RoPE at block start) |
| `libr4d/r4d_qsa_score_bf16.hip` | QSA indexer: relu-sum block scoring (4 index heads) |
| `libr4d/r4d_qsa_select_bf16.hip` | QSA indexer: exact top-512 radix selection (two forms, byte-identical) |
| `libr4d/r4d_qsa_tail_store_bf16.hip` | QSA indexer: raw-key tail ring (the ≤3 tokens past the last complete block; state, not scratch) |
| `libr4d/r4d_qsa_work_bf16.hip` | QSA indexer: q-projection + per-query work list for prefill |
| `libr4d/r4d_gdn_kkt_solve_k128_c64_bf16.hip` | GDN chunked prefill: per-64-token-chunk `A = (I + strict_lower(β·K·Kᵀ ⊙ decay))⁻¹` |
| `libr4d/r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip` | GDN chunked prefill: parallel chunk scan (`-mcumode` required) |
| `libr4d/r4d_gdn_conv_w4_h128_bf16.hip` | GDN short conv (lifted in case the conv step is the next hotspot) |
| `libr4d/r4d.h`, `r4d_args.h`, `r4d_emit.h`, `r4d_common.h`, `r4d_gdn_args.h`, `r4d_gdn_wmma.h`, `r4d_gdn_conv_tap.h` | headers the units above include |
| `abi/rad_abi.h`, `rad_plugin.h`, `rad_types.h`, `rad_encoding.h`, `rad_yarn.h` | ABI headers included by `r4d_args.h`/`r4d_emit.h` |
| `arch/common/rad_qsa.h` | host-side QSA block definition (semantic reference for the integration) |

Not vendored: the rest of libr4d (attention/MoE/GEMM/all-reduce/AR families — the engine has its
own), the Radiance runtime/core, the container and the model format. We take kernels and ideas,
not the container or the w4nl64a8h expert quant.

## Changes made to the vendored files

None. Every file is byte-identical to the zip. Build integration lives outside this directory:
`tools/port/flash_hip/CMakeLists.txt` target `flash_hip_r4d` (per-unit flags copied from the
source `libr4d/CMakeLists.txt`: everything `-ffp-contract=off`, the chunk scan additionally
`-mcumode`; gfx1201; HIP standard 17, as upstream builds libr4d).
