#!/bin/bash
# Fetch the campaign GGUF files into ~/llm/models and check them against models_md5.txt (taken on a6000).
mkdir -p ~/llm/models && cd ~/llm/models
for u in Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf Qwen/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_k_m.gguf ggml-org/SmolVLM-500M-Instruct-GGUF/SmolVLM-500M-Instruct-Q8_0.gguf ggml-org/SmolVLM-500M-Instruct-GGUF/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf; do
  f=$(basename $u); [ -s $f ] || { if command -v curl >/dev/null; then curl -sSfL -o $f https://huggingface.co/${u%/*}/resolve/main/$f; else wget -qO $f https://huggingface.co/${u%/*}/resolve/main/$f; fi; } || echo "FAIL $u"
done
md5sum -c ~/llm/models_md5.txt && echo MODELS_OK
