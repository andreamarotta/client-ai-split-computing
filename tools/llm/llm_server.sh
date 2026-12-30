#!/bin/bash
# Server side of the LLM campaign: ggml-rpc-server (split placements, weight cache -c) and one llama-server per model
# (offload placement), all on the GPU, bound to the server's LAN address. Usage: llm_server.sh start|stop|status [ip]
# The rpc-server is unauthenticated: run it only for the measurement windows, on the lab LAN.
cd ~/llm; B=${LLM_BIN:-~/llm/llama.cpp/build-cuda/bin}; export LD_LIBRARY_PATH=${LLM_LIBS:-~/llm/cuda/lib}:$B:$LD_LIBRARY_PATH   # $B: the RPATH of a copied build points at the build host
hc() { if command -v curl >/dev/null; then curl -sf "$1" 2>/dev/null; else wget -qO- "$1" 2>/dev/null; fi; }   # rtx4090 and the Celeron have no curl
IP=${2:-$(ip route get 192.0.2.3 | grep -oP 'src \K\S+')}
M=~/llm/models
case $1 in
start)
  setsid $B/ggml-rpc-server -H $IP -p 50052 -c > rpc_server.log 2>&1 < /dev/null & echo $! > rpc_server.pid
  for spec in "8080 qwen2.5-0.5b-instruct-q4_k_m.gguf" "8083 qwen2.5-0.5b-instruct-q8_0.gguf" "8081 qwen2.5-1.5b-instruct-q4_k_m.gguf" \
              "8082 SmolVLM-500M-Instruct-Q8_0.gguf --mmproj $M/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf"; do
    set -- $spec; p=$1; f=$2; shift 2
    setsid $B/llama-server -m $M/$f "$@" -ngl 999 -np 1 -c 2048 --host $IP --port $p --no-webui > llama_server_$p.log 2>&1 < /dev/null & echo $! > llama_server_$p.pid
  done
  for p in 8080 8083 8081 8082; do for i in $(seq 120); do hc http://$IP:$p/health >/dev/null && break; sleep 1; done; echo "$p $(hc http://$IP:$p/health)"; done
  ;;
stop)
  for f in rpc_server.pid llama_server_*.pid; do [ -f $f ] && kill $(cat $f) 2>/dev/null; rm -f $f; done; echo stopped ;;
status)
  for f in rpc_server.pid llama_server_*.pid; do [ -f $f ] && echo "$f $(ps -o pid=,etime=,rss= -p $(cat $f) || echo dead)"; done ;;
esac
