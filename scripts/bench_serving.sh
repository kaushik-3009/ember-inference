#!/usr/bin/env bash
# Start a server, wait for /health, run the load generator over a set of workloads/rates, stop it.
#
# Usage: scripts/bench_serving.sh <engine> <label> [rates...]
#   engine: ember | vllm | llamacpp
#   rates default to: inf 0.5 1 2 (req/s; inf = offline, all requests at t=0)
# Env: EMBER_MODELS (default ~/models), NUM_REQUESTS (default 32), WORKLOADS (default "chat long"),
#      PORT (default 8011), EMBER_MODEL (Ember only; default qwen3-0.6b, or qwen3.5-0.8b),
#      EMBER_SRC (Ember only: run the server from this checkout, e.g. a baseline worktree),
#      FRESH_TRITON_CACHE=1 (empty Triton kernel cache for this server),
#      plus engine-specific: EMBER_ARGS (e.g. "--engine static",
#      "--kv-dtype float32"), VLLM_DTYPE (default float16), VLLM_VENV.
# For Ember, /metrics is sampled every 0.5 s during each run into bench/results/metrics_*.tsv
# (time, running, waiting, kv usage, preemptions).
set -uo pipefail
cd "$(dirname "$0")/.."
engine="$1"; label="$2"; shift 2
rates=("$@"); [[ ${#rates[@]} -eq 0 ]] && rates=(inf 0.5 1 2)
MODELS="${EMBER_MODELS:-$HOME/models}"
PORT="${PORT:-8011}"
N="${NUM_REQUESTS:-32}"
EMBER_MODEL="${EMBER_MODEL:-qwen3-0.6b}"
served="qwen3-0.6b"
[[ "$engine" == ember ]] && served="$EMBER_MODEL"
PY="$HOME/.venvs/ember/bin/python"
log="/tmp/bench_server_${label}.log"

# FRESH_TRITON_CACHE=1: start the server with an empty Triton kernel cache, like a fresh
# deployment, so JIT compiles that happen mid-serving are measured (a warm ~/.triton hides them).
if [[ "${FRESH_TRITON_CACHE:-0}" == 1 ]]; then
  export TRITON_CACHE_DIR; TRITON_CACHE_DIR="$(mktemp -d /tmp/triton-cache-XXXX)"
  trap_cache="$TRITON_CACHE_DIR"
fi

case "$engine" in
  ember)
    # EMBER_SRC: run the server from another checkout (a baseline commit's worktree).
    (cd "${EMBER_SRC:-.}" && exec "$PY" -m ember.server --model-dir "$MODELS/$EMBER_MODEL" \
      --served-model-name "$EMBER_MODEL" --port "$PORT" --max-batch-size 8 --max-model-len 1024 \
      ${EMBER_ARGS:-}) >"$log" 2>&1 &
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
# On exit: stop the server; if an engine step failed, keep its full log (with the traceback)
# next to the results, since /tmp does not survive a WSL restart.
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null
  [[ -n "${trap_cache:-}" ]] && rm -rf "$trap_cache"
  grep -q "engine step failed" "$log" 2>/dev/null && cp "$log" "bench/results/server_${label}_FAILED.log"' EXIT

for _ in $(seq 1 600); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  if ! kill -0 $pid 2>/dev/null; then echo "server exited; log tail:"; tail -n 30 "$log"; exit 1; fi
  sleep 0.5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy"; tail -n 30 "$log"; exit 1; }
# Ember: keep the startup memory plan (KV blocks, state slots, activation reserve) with the run.
[[ "$engine" == ember ]] && grep -E "paged KV|state slots|profiled" "$log" | tee "bench/results/server_${label}.log"

sample_metrics() {  # Ember only: running / waiting / kv usage / preemptions every 0.5 s
  printf 't\trunning\twaiting\tkv_usage\tpreemptions\tslot_usage\tprefix_hit_tokens\tprefix_query_tokens\tswap_outs\tspec_draft\tspec_accepted\n'
  while true; do
    curl -sf "http://127.0.0.1:$PORT/metrics" | awk -v t="$(date +%s.%N)" '
      /^ember_num_requests_running /{r=$2} /^ember_num_requests_waiting /{w=$2}
      /^ember_kv_cache_usage_ratio /{k=$2} /^ember_num_preemptions_total /{p=$2}
      /^ember_state_slot_usage_ratio /{s=$2}
      /^ember_prefix_cache_hit_tokens_total /{h=$2} /^ember_prefix_cache_query_tokens_total /{q=$2}
      /^ember_swap_outs_total /{x=$2}
      /^ember_spec_draft_tokens_total /{d=$2} /^ember_spec_accepted_tokens_total /{a=$2}
      END{printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", t, r, w, k, p, s, h, q, x+0, d+0, a+0}'
    sleep 0.5
  done
}

for wl in ${WORKLOADS:-chat long}; do
  for rate in "${rates[@]}"; do
    sampler=""
    tsv="bench/results/metrics_${label}_${wl}_r${rate}.tsv"
    if [[ "$engine" == ember ]]; then sample_metrics >"$tsv" & sampler=$!; fi
    "$PY" -m bench.loadgen --url "http://127.0.0.1:$PORT" --model "$served" --workload "$wl" --num-requests "$N" \
      --rate "$rate" --label "${label}_${wl}_r${rate}" 2>&1 | grep -v "^raw:"
    if [[ -n "$sampler" ]]; then
      kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
      awk -F'\t' 'NR>1 && $2!=""{if($2>mr)mr=$2; if($4>mk)mk=$4; if(p0=="")p0=$5; p=$5
          if(h0=="")h0=$7; h=$7; if(q0=="")q0=$8; q=$8; if(x0=="")x0=$9; x=$9; if(d0=="")d0=$10; d=$10; if(a0=="")a0=$11; a=$11}
        END{hr = 0; if (q - q0 > 0) hr = 100 * (h - h0) / (q - q0)
            printf "server: peak running %d, peak kv usage %.2f, preemptions in this run %d,", mr, mk, p-p0
            printf " prefix cache hit %.0f%% of %d tokens, swap-outs %d", hr, q-q0, x-x0
            if (d - d0 > 0) printf ", spec accepted %d of %d drafts (%.0f%%)", a-a0, d-d0, 100*(a-a0)/(d-d0)
            printf "\n"}' "$tsv"
    fi
  done
done
