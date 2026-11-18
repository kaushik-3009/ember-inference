#!/usr/bin/env bash
# Interleaved repeats of Ember serving configs, for A/B comparisons with variance (E-11 showed
# single runs are not reliable on this host-bound engine).
# Usage: scripts/bench_repeat.sh <label> <repeats> <rates...> -- <configA args> -- <configB args> ...
# Each config is a string of extra server args (EMBER_ARGS), optionally prefixed with
# "model=<dir under ~/models> " to pick the model and/or "src=<checkout> " to run the server from
# another git worktree (e.g. a baseline commit); runs go A1 B1 A2 B2 ...
# Example: scripts/bench_repeat.sh w16ab 3 inf 0.5 -- "--weight-dtype float16" -- "--weight-dtype float32"
set -uo pipefail
cd "$(dirname "$0")/.."
label="$1"; reps="$2"; shift 2
rates=(); while [[ $# -gt 0 && "$1" != "--" ]]; do rates+=("$1"); shift; done
configs=(); while [[ $# -gt 0 ]]; do shift; [[ $# -gt 0 ]] && { configs+=("$1"); shift; }; done
echo "commit $(git rev-parse --short HEAD); configs: ${configs[*]}"
for r in $(seq 1 "$reps"); do
  for i in "${!configs[@]}"; do
    cfg="${configs[$i]}"; model="${EMBER_MODEL:-qwen3-0.6b}"; src=""
    while [[ "$cfg" == model=* || "$cfg" == src=* ]]; do  # leading key=value prefixes
      kv="${cfg%% *}"
      case "$kv" in model=*) model="${kv#model=}" ;; src=*) src="${kv#src=}" ;; esac
      [[ "$cfg" == *" "* ]] && cfg="${cfg#* }" || cfg=""
    done
    EMBER_SRC="$src" EMBER_MODEL="$model" EMBER_ARGS="$cfg" \
      bash scripts/bench_serving.sh ember "${label}-c$((i+1))-rep${r}" "${rates[@]}"
  done
done
