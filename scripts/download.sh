#!/usr/bin/env bash
# Download a model snapshot pinned to an exact commit, then verify the safetensors SHA-256
# against the LFS pointer the Hub publishes.
# Usage: scripts/download.sh [qwen3-0.6b]
# Models land in $EMBER_MODELS (default: ~/models), on the WSL ext4 filesystem (ADR-0002).
set -euo pipefail

MODELS_DIR="${EMBER_MODELS:-$HOME/models}"
name="${1:-qwen3-0.6b}"

case "$name" in
  qwen3-0.6b)
    repo="Qwen/Qwen3-0.6B"
    rev="c1899de289a04d12100db370d81485cdf75e47ca"
    files=(config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt LICENSE model.safetensors)
    ;;
  *) echo "unknown model: $name" >&2; exit 2 ;;
esac

dest="$MODELS_DIR/$name"
mkdir -p "$dest"
for f in "${files[@]}"; do
  if [[ -s "$dest/$f" ]]; then echo "have  $f"; continue; fi
  echo "fetch $f"
  curl -fsSL --retry 3 -o "$dest/$f.part" "https://huggingface.co/$repo/resolve/$rev/$f"
  mv "$dest/$f.part" "$dest/$f"
done

# Verify every LFS file against the sha256 in its pointer file.
for f in "${files[@]}"; do
  pointer="$(curl -fsL "https://huggingface.co/$repo/raw/$rev/$f" || true)"
  if grep -q '^oid sha256:' <<<"$pointer"; then
    want="$(sed -n 's/^oid sha256://p' <<<"$pointer")"
    got="$(sha256sum "$dest/$f" | cut -d' ' -f1)"
    if [[ "$want" != "$got" ]]; then echo "SHA MISMATCH $f: want $want got $got" >&2; exit 1; fi
    echo "sha256 ok $f"
  fi
done
echo "$repo@$rev" > "$dest/REVISION"
echo "done: $dest"
