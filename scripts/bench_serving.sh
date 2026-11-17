#!/usr/bin/env bash
# Start a server, wait for /health, run the load generator over a set of workloads/rates, stop it.
#
# Usage: scripts/bench_serving.sh <engine> <label> [rates...]
#   engine: ember | vllm | llamacpp
#   rates default to: inf 0.5 1 2 (req/s; inf = offline, all requests at t=0)
# Env: EMBER_MODELS (default ~/models), NUM_REQUESTS (default 32), WORKLOADS (default "chat long"),
#      PORT (default 8011), plus engine-specific: VLLM_DTYPE (default float16), VLLM_VENV.
set -uo pipefail
cd "$(dirname "$0")/.."
engine="$1"; label="$2"; shift 2
rates=("$@"); [[ ${#rates[@]} -eq 0 ]] && rates=(inf 0.5 1 2)
MODELS="${EMBER_MODELS:-$HOME/models}"
PORT="${PORT:-8011}"
N="${NUM_REQUESTS:-32}"
PY="$HOME/.venvs/ember/bin/python"
log="/tmp/bench_server_${label}.log"

case "$engine" in
  ember)
    "$PY" -m ember.server --model-dir "$MODELS/qwen3-0.6b" --served-model-name qwen3-0.6b \
      --port "$PORT" --max-batch-size 8 --max-model-len 1024 >"$log" 2>&1 &
    ;;
  vllm)
    VLLM_VENV="${VLLM_VENV:-$HOME/.venvs/vllm}"
    "$VLLM_VENV/bin/vllm" serve "$MODELS/qwen3-0.6b" --served-model-name qwen3-0.6b \
      --port "$PORT" --dtype "${VLLM_DTYPE:-float16}" --max-model-len 1024 \
      --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.75}" --kv-cache-memory "${VLLM_KV_BYTES:-1000000000}" \
      ${VLLM_EXTRA:-} >"$log" 2>&1 &
    # On this 4 GB GPU: 0.85 fails (only ~3.18 GiB free under WDDM) and the automatic KV sizing
    # leaves 8 blocks after CUDA-graph capture; vLLM's own log recommends an explicit size.
    ;;
  llamacpp)
    LLAMA_BIN="${LLAMACPP_DIR:-$HOME/src/llama.cpp}/build/bin/llama-server"
    PAR="${LLAMA_PARALLEL:-8}"
    "$LLAMA_BIN" -m "$MODELS/qwen3-0.6b-${LLAMA_GGUF_TYPE:-f16}.gguf" --alias qwen3-0.6b \
      --port "$PORT" -ngl 99 --parallel "$PAR" --ctx-size $((PAR * 1024)) --cont-batching \
      --jinja ${LLAMA_EXTRA:-} >"$log" 2>&1 &
    ;;
  *) echo "unknown engine $engine" >&2; exit 2 ;;
esac
pid=$!
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null' EXIT

for _ in $(seq 1 600); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  if ! kill -0 $pid 2>/dev/null; then echo "server exited; log tail:"; tail -n 30 "$log"; exit 1; fi
  sleep 0.5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy"; tail -n 30 "$log"; exit 1; }

for wl in ${WORKLOADS:-chat long}; do
  for rate in "${rates[@]}"; do
    "$PY" -m bench.loadgen --url "http://127.0.0.1:$PORT" --workload "$wl" --num-requests "$N" \
      --rate "$rate" --label "${label}_${wl}_r${rate}" 2>&1 | grep -v "^raw:"
  done
done
