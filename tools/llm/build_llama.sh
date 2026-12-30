#!/bin/bash
# Build llama.cpp at the campaign's pinned commit in ~/llm/llama.cpp. Usage: build_llama.sh cpu|cuda|vulkan [cuda_arch]
# Toolchains that are missing system-wide (cmake, ninja, nvcc, glslc) come from a user-local conda-forge env in ~/llm/tc: no sudo.
set -ex
COMMIT=7f106b545965d601eb875ec8d2381288ee9b98f9
KIND=${1:-cpu}; ARCH=${2:-native}
mkdir -p ~/llm && cd ~/llm
MM=~/llm/bin/micromamba
if [ ! -x $MM ]; then
  case $(uname -m) in aarch64) P=linux-aarch64;; *) P=linux-64;; esac
  U=https://micro.mamba.pm/api/micromamba/$P/latest
  if command -v curl >/dev/null; then curl -Ls $U; else wget -qO- $U; fi | tar -xj bin/micromamba
fi
export MAMBA_ROOT_PREFIX=~/llm/mamba
PKGS="cmake ninja"
command -v git >/dev/null || PKGS="$PKGS git"          # hosts without git (Celeron)
[ $KIND = vulkan ] && PKGS="$PKGS shaderc libvulkan-headers libvulkan-loader spirv-headers"
[ -d ~/llm/tc ] || $MM create -y -p ~/llm/tc -c conda-forge $PKGS
export PATH=~/llm/tc/bin:$PATH
if [ ! -d llama.cpp ]; then git init -q llama.cpp; fi
cd llama.cpp
git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp $COMMIT && git checkout -q FETCH_HEAD
OPTS="-DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF"
case $KIND in
  cuda)   OPTS="$OPTS -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc";;
  vulkan) OPTS="$OPTS -DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR=$HOME/llm/tc/include -DVulkan_LIBRARY=$HOME/llm/tc/lib/libvulkan.so -DVulkan_GLSLC_EXECUTABLE=$HOME/llm/tc/bin/glslc";;
esac
cmake -S . -B build-$KIND -G Ninja $OPTS
cmake --build build-$KIND -j $(nproc)
ls build-$KIND/bin; git rev-parse HEAD
echo BUILD_OK
