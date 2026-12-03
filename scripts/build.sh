#!/usr/bin/env bash
# Build the patched llama.cpp for Windows (Vulkan, static) in an MSYS2 UCRT64 shell.
# Needs: pacman -S git mingw-w64-ucrt-x86_64-{gcc,cmake,ninja,shaderc,glslang,vulkan-headers,vulkan-loader}
# usage: bash scripts/build.sh <work-dir>   (safe to run again)
# Result: <work-dir>/llama.cpp/build-rel/bin/llama-server.exe (this folder is what Lemonade's vulkan_bin points to)
set -euo pipefail
BASE=779b413a673d8c05b3be7c7108bf5d5e45841f9b
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:?usage: build.sh <work-dir>}"
mkdir -p "$WORK"
cd "$WORK"
[ -d llama.cpp ] || git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
PATCH="$HERE/patches/opt18.patch"
if git apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "patch already applied"
else
  git checkout --detach "$BASE"
  git apply --check "$PATCH"
  git apply "$PATCH"
fi
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-static -static-libgcc -static-libstdc++"
cmake --build build-rel -j --target llama-server llama-bench llama-perplexity test-backend-ops
echo "BUILD_OK: $WORK/llama.cpp/build-rel/bin"
