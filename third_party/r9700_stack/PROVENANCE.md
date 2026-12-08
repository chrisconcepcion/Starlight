# third_party/r9700_stack - provenance

Upstream: <https://github.com/bkvargyas/r9700-stack> - Apache License 2.0, Copyright 2026 Brian Vargyas.
`LICENSE` and `NOTICE` in this directory are the upstream files, verbatim (the NOTICE carves items out of the
grant; see `THIRD_PARTY_NOTICES.md` at the repository root: none of them is vendored here).

| pin | value |
|:--|:--|
| commit vendored from | `38120b9493b593e23214ea3167cc08bc747016c1` (2026-10-12) |
| `kernels/` also byte-identical at | `02bab38cbaf1a76d8826c7434e9bdd096f774cef` (2026-10-11) |

## Rules

1. A vendored file is `verbatim` (its SHA-256 below equals the upstream file at the pinned commit) or `modified`
   (it carries a prominent "modified by starlight" notice at the top, and the change is described here).  Prefer
   `verbatim` plus separate glue under `src/`: an upstream update is then a plain diff.
2. **Build flags are part of the numerics.**  Upstream builds every kernel with
   `--offload-arch=gfx1201 -O3 -std=c++17 -DNDEBUG -ffp-contract=off` and no device `printf` / `assert` (no
   `hidden_hostcall_buffer` in the object: the upstream library's own P2P-safety check).  A vendored file compiled
   with the engine's default contraction is a different kernel, so the flags are set per file in CMake and a cell
   checks the object for the hostcall note.
3. **Integration mode** (decided per file, not by assumption):
   `A` = compiled into the engine's HIP object library by the engine's ROCm 6.3.3 compiler; `B` = built device-only
   with the ROCm 7.2.4 tree into a code-object ELF that the engine loads once at boot (`hipModuleLoad`), with a
   build-time generated symbol table (a missing symbol fails loudly).
4. A row is added in the same commit that adds the file.

## Files

| vendored path | upstream path | state | SHA-256 (as vendored) | mode | flags | modification note |
|:--|:--|:--|:--|:--|:--|:--|
| (none yet) | | | | | | |
