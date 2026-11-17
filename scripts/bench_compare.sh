#!/usr/bin/env bash
# Run the same serving workloads against Ember, vLLM and llama.cpp, one engine at a time.
# Usage: scripts/bench_compare.sh <label-suffix> [rates...]   (default rates: inf 0.25 0.5 1 2)
# Run on an otherwise idle machine: Ember's decode is host-bound, so CPU contention skews it.
set -uo pipefail
cd "$(dirname "$0")/.."
suffix="$1"; shift
rates=("$@"); [[ ${#rates[@]} -eq 0 ]] && rates=(inf 0.25 0.5 1 2)
echo "commit $(git rev-parse --short HEAD)"
for engine in ${ENGINES:-ember vllm llamacpp}; do
  bash scripts/bench_serving.sh "$engine" "${engine}-${suffix}" "${rates[@]}"
done
