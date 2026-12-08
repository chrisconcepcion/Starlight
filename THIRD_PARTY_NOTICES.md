# Third-party notices

starlight is licensed under the Apache License 2.0 (`LICENSE`).  This file lists the third-party source that is bundled
in this repository, where it lives, which version is pinned, and under which terms.  Each component's own license
text stays next to its source; nothing here replaces those texts.

Vendored GPU kernels (sections 4 and 5) are tracked file by file in a `PROVENANCE.md` next to the source: upstream
path, SHA-256 of the file as vendored, `verbatim` or `modified`, the compile flags the numerics depend on, and how
the file is integrated.  A `verbatim` file is byte-identical to the pinned upstream commit, so an upstream update is
a plain diff; starlight-specific glue lives in separate files under `src/`.  A `modified` file carries a prominent
"modified by starlight" notice at its top (Apache-2.0 section 4(b)) and a description in `PROVENANCE.md`.

## 1. cpp-httplib

`third_party/cpp-httplib/` - header-only HTTP library, version 0.18.3.  MIT License, Copyright (c) 2017 yhirose.
License text: `third_party/cpp-httplib/LICENSE`.

## 2. nlohmann/json

`third_party/nlohmann/` - JSON for Modern C++, version 3.12.0.  MIT License, Copyright (c) 2013-2025 Niels Lohmann.
License text: `third_party/nlohmann/LICENSE.MIT`.

## 3. utf8proc

`third_party/utf8proc/` - Unicode normalization library.  MIT ("expat") License, Copyright (c) 2014-2021 Steven G.
Johnson, Jiahao Chen, Peter Colberg, Tony Kelman, Scott P. Jones and other contributors; Copyright (c) 2009 Public
Software Group e. V., Berlin, Germany; plus the Unicode data license for the character tables.  License text:
`third_party/utf8proc/LICENSE.md`.

## 4. r9700-stack (RDNA4 / gfx1201 kernels for Qwen3.8-Flash-Next)

`third_party/r9700_stack/` - Apache License 2.0, Copyright 2026 Brian Vargyas.
Upstream: <https://github.com/bkvargyas/r9700-stack>.  Pinned commit `38120b9493b593e23214ea3167cc08bc747016c1`
(2026-10-12); the `kernels/` tree is byte-identical at `02bab38cbaf1a76d8826c7434e9bdd096f774cef` (2026-10-11).
`LICENSE` and `NOTICE` are the upstream files, verbatim.

The upstream NOTICE carves three things out of its Apache-2.0 grant or marks them third-party: the vendored
`kernels/third_party/davetha/` LRU expert cache, the MXFP4 x FP8 GEMM files (`r9k_moe_mxfp4a8.hip`,
`r9k_gemm_fp8.hip`), and a chat template.  **None of those is vendored here**; the files that are vendored are the
`r9k_*` kernels listed in `third_party/r9700_stack/PROVENANCE.md`, whose headers read
`SPDX-License-Identifier: Apache-2.0` / `Copyright 2026 Brian Vargyas`.

## 5. R9V (llama.cpp-derived GGUF kernels for gfx1201)

`third_party/r9v/` - Apache License 2.0, Copyright 2026 Dylan (Dyluhn).
Upstream: <https://github.com/Dyluhn/R9V>.  Pinned commit `aeee44ff9e37e973bf435bcd8bb0688e9ef1cc29` (2026-09-25).
`LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md` are the upstream files, verbatim.

R9V's kernels consume GGUF quantization primitives that are copied or adapted from **llama.cpp / ggml** (MIT
License, Copyright (c) 2023-2024 The ggml authors; R9V's annotations identify llama.cpp revision `b2899`: `mmq.cu`,
`mmvq.cu`, `convert.cu`, `vecdotq.cuh`, `ggml-common.h`) and from the **vLLM GGUF plugin** and **vLLM** (Apache
License 2.0).  The MIT permission notice is reproduced in `third_party/r9v/THIRD_PARTY_NOTICES.md` and applies to
every file vendored from that directory that carries those primitives.

R9V's model-weight licenses (Qwen Community License 1.0 for the Qwen3.8 Flash Next weights and their derived GGUF
artifacts) are **not** covered by the source licenses above; they govern the artifacts, which this repository does
not contain.

Nothing is vendored from either directory yet (the file tables in the two `PROVENANCE.md` files are empty); a row is
added in the same commit that adds the file.

## 6. agention-gyro (Gyro trellis tensor formats: reference decoder, spec)

`tools/gyro/reference/` - the written specification (`SPEC.md`) and the C reference decoder / encoder with the
normative 2048-point codebook (`src/tq_ref.c`, `src/tq_ref.h`, `src/tq_codebook.c`) of the Gyro formats TQ2_T, TQK4..7
and TQP5..7 and the block-Hadamard rotation.  AgentionAI (Laurent Zuijdwijk), Apache License 2.0, from
gitlab.com/agentionai-group/agention-gyro at the commit recorded in `docs/nvidia/donor_imports.json` (imported
byte-identical by `tools/port/donor_import.py`; only a two-line "Derived from" comment is put in front of each C file).
`tools/gyro/reference/LICENSE` and `NOTICE` are the upstream files, verbatim.  Used as the oracle for
`tools/gyro/`: the decoder and the GPU kernels there are written from the specification and checked bit for bit
against this reference.

## 7. GGUF kernels (`src/kernels/gguf/`)

`src/kernels/gguf/` - the GGUF-native CUDA kernels of the Flash engine (`cuda/`, and the headers under `include/slgguf/`; the HIP port in `tools/port/flash_hip/` is built from the same sources).
The base code is the work of Jesús Gulfo, MIT License, Copyright (c) 2026 Jesús Gulfo (license text: `src/kernels/gguf/LICENSE`), changed by starlight: the namespace and the include
folder carry starlight's name (`slgguf`), and starlight's Gyro trellis type was added in `cuda/iq_kernels.cu`.  The `trellis_*` files in `cuda/` are the Gyro trellis decode, adapted
from agentionai/llama.cpp and Strata (both MIT; Laurent Zuijdwijk, Niko1221) and copied with changes for starlight's types and shapes.
`THIRD_PARTY_LICENSES` in `src/kernels/gguf/` holds the licenses of the projects that base code itself includes or derives from (Strata, ggml and llama.cpp, llama.cpp gguf-py, stb_image).
