# third_party/r9v - provenance

Upstream: <https://github.com/Dyluhn/R9V> - Apache License 2.0, Copyright 2026 Dylan (Dyluhn).
`LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md` in this directory are the upstream files, verbatim.  The
GGUF quantization primitives in R9V's kernels are copied or adapted from llama.cpp / ggml (MIT); the MIT permission
notice is in `THIRD_PARTY_NOTICES.md` here and applies to every file vendored from this directory that carries them.

| pin | value |
|:--|:--|
| commit vendored from | `aeee44ff9e37e973bf435bcd8bb0688e9ef1cc29` (2026-09-25) |
| kernel sources | `runtimes/qwen38-flash-next-gfx1201-v1/retained-mtp4/kernels/` (dense MMVQ, tiered IQ MoE, WMMA MoE, hyper-connection and drafter kernels); GGUF plugin headers (`vecdotq_hip.cuh`, `ggml-common_hip.h`) under `runtimes/qwen38-flash-next-gfx1201-mtp4-v3/sources/*/csrc/gguf/` |

## Rules

1. A vendored file is `verbatim` (its SHA-256 below equals the upstream file at the pinned commit) or `modified`
   (it carries a prominent "modified by starlight" notice at the top, and the change is described here).  R9V's
   kernels are written against PyTorch / vLLM glue: removing that glue (torch tensor arguments, `TORCH_LIBRARY`
   registration) is the expected modification, so most files here will be `modified`; keep every such change
   inside the glue boundary and leave the kernel bodies untouched.
2. The same numerics rule as `../r9700_stack/PROVENANCE.md`: per-file compile flags live in CMake and are recorded
   in the row.
3. A row is added in the same commit that adds the file.

## Files

| vendored path | upstream path | state | SHA-256 (as vendored) | mode | flags | modification note |
|:--|:--|:--|:--|:--|:--|:--|
| (none yet) | | | | | | |
