#!/usr/bin/env bash
# Build llama.cpp (baseline only) with CUDA for this GPU and convert Qwen3-0.6B to GGUF.
# Usage: scripts/setup_llamacpp.sh [git-ref]   (default: master; the resolved SHA is recorded)
set -euo pipefail
REF="${1:-master}"
SRC="${LLAMACPP_DIR:-$HOME/src/llama.cpp}"
MODELS="${EMBER_MODELS:-$HOME/models}"
ARCH="${CUDA_ARCH:-75}"
mkdir -p "$(dirname "$SRC")"
if [[ ! -d "$SRC/.git" ]]; then
  git clone -q --filter=blob:none https://github.com/ggml-org/llama.cpp "$SRC"
fi
git -C "$SRC" fetch -q origin "$REF"
git -C "$SRC" checkout -q FETCH_HEAD
echo "llama.cpp commit: $(git -C "$SRC" rev-parse HEAD)"
cmake -S "$SRC" -B "$SRC/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/tmp/llamacpp_cmake.log 2>&1
cmake --build "$SRC/build" --target llama-server llama-bench -j"${JOBS:-4}" >/tmp/llamacpp_build.log 2>&1
"$SRC/build/bin/llama-server" --version 2>&1 | tail -n 2

# The converter gets its own venv from llama.cpp's pinned requirements (CPU torch, sentencepiece,
# transformers 4.57), so it never changes Ember's environment.
CONV="$HOME/.venvs/llamacpp"
if [[ ! -x "$CONV/bin/python" ]]; then
  export PATH="$HOME/.local/bin:$PATH"
  uv venv -q --python 3.12 "$CONV"
  VIRTUAL_ENV="$CONV" uv pip install -q --index-strategy unsafe-best-match \
    -r "$SRC/requirements/requirements-convert_hf_to_gguf.txt"
fi
PY="$CONV/bin/python"
for t in f32 f16; do
  out="$MODELS/qwen3-0.6b-$t.gguf"
  [[ -s "$out" ]] || "$PY" "$SRC/convert_hf_to_gguf.py" "$MODELS/qwen3-0.6b" --outtype "$t" --outfile "$out" >/tmp/gguf_$t.log 2>&1
  ls -la "$out"
done
