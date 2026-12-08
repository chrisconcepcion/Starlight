#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LLAMA="${LLAMA_TREE:-/home/alice/wt-llama-dflash2}"
B="${LLAMA_CPU_BUILD:-/home/alice/llama_cpu_build}"
OUT="${OUT:-/home/alice/artifacts_bin}"
JOBS="${JOBS:-6}"
[ -f "$LLAMA/tools/mtmd/mtmd.h" ] || { echo "build_flash_vision_cpu: no libmtmd in $LLAMA (set LLAMA_TREE)" >&2; exit 2; }
cmake -S "$LLAMA" -B "$B" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_HIP=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF \
    -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF > "$B.configure.log" 2>&1 || { tail -20 "$B.configure.log"; exit 3; }
cmake --build "$B" --target mtmd -j"$JOBS" > "$B.build.log" 2>&1 || { tail -30 "$B.build.log"; exit 3; }
mkdir -p "$OUT"
TMP="$OUT/flash_vision_cpu.tmp.$$"
DEFS=""
grep -q mtmd_helper_init_opt_default "$LLAMA/tools/mtmd/mtmd-helper.h" && DEFS="-DFLASH_VISION_HELPER_OPT"
DEFS="$DEFS ${FLASH_VISION_EXTRA_DEFS:-}"
g++ -O2 -std=c++17 $DEFS -Wno-deprecated-declarations -I "$LLAMA/tools/mtmd" -I "$LLAMA/include" -I "$LLAMA/ggml/include" "$REPO/tools/vision/flash_vision_cpu.cpp" -o "$TMP" \
    -Wl,--start-group "$B/tools/mtmd/libmtmd.a" "$B/src/libllama.a" "$B/ggml/src/libggml.a" "$B/ggml/src/libggml-cpu.a" "$B/ggml/src/libggml-base.a" "$B/vendor/hash/libvendor-hash.a" -Wl,--end-group -lpthread -ldl -lm
SHA="$(sha256sum "$TMP" | cut -c1-16)"
mv -f "$TMP" "$OUT/flash_vision_cpu_$SHA.bin"
chmod +x "$OUT/flash_vision_cpu_$SHA.bin"
cp -f "$OUT/flash_vision_cpu_$SHA.bin" "$OUT/flash_vision_cpu"
echo "built $OUT/flash_vision_cpu_$SHA.bin ($(stat -c %s "$OUT/flash_vision_cpu_$SHA.bin") bytes); llama.cpp tree $LLAMA"
ldd "$OUT/flash_vision_cpu" | sed 's/^/  /'
