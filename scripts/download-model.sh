#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Explicit, resumable download of the official Google QAT Q4_0 GGUF checkpoint.
set -euo pipefail

MODEL_REPO="google/gemma-4-26B-A4B-it-qat-q4_0-gguf"
MODEL_FILE="gemma-4-26B_q4_0-it.gguf"
MODEL_SHA256="3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d"
MODEL_URL="https://huggingface.co/${MODEL_REPO}/resolve/main/${MODEL_FILE}?download=true"
MODEL_DIR=${1:-models}
MODEL_PATH_FILE=${2:-.g4-model}

if [[ $# -gt 2 ]]; then
  echo "usage: $0 [MODEL_DIR] [MODEL_PATH_FILE]" >&2
  exit 2
fi

command -v curl >/dev/null || {
  echo "g4 model download: curl is required" >&2
  exit 1
}
if command -v sha256sum >/dev/null; then
  CHECKSUM_TOOL=sha256sum
elif command -v shasum >/dev/null; then
  CHECKSUM_TOOL=shasum
else
  echo "g4 model download: sha256sum or shasum is required" >&2
  exit 1
fi

verify_checksum() {
  local path=$1
  local actual
  if [[ "$CHECKSUM_TOOL" == sha256sum ]]; then
    actual=$(sha256sum "$path")
  else
    actual=$(shasum -a 256 "$path")
  fi
  actual=${actual%% *}
  if [[ "$actual" != "$MODEL_SHA256" ]]; then
    echo "g4 model download: SHA-256 mismatch for $path" >&2
    echo "Expected: $MODEL_SHA256" >&2
    echo "Actual:   $actual" >&2
    return 1
  fi
  echo "Verified SHA-256: $MODEL_SHA256"
}

mkdir -p "$MODEL_DIR"
MODEL_DIR_ABS=$(cd "$MODEL_DIR" && pwd -P)
DESTINATION="${MODEL_DIR_ABS}/${MODEL_FILE}"
PARTIAL="${DESTINATION}.part"

if [[ -r "$DESTINATION" ]]; then
  echo "Model already exists: $DESTINATION"
  verify_checksum "$DESTINATION"
else
  echo "Official source: https://huggingface.co/${MODEL_REPO}"
  echo "License: Apache-2.0; review the model card before downloading."
  echo "Download size: approximately 14.4 GB"
  echo "Destination: $DESTINATION"

  CURL_ARGS=(
    --fail
    --location
    --retry 3
    --retry-delay 2
    --continue-at -
    --output "$PARTIAL"
  )

  TOKEN_CONFIG=""
  cleanup() {
    if [[ -n "$TOKEN_CONFIG" && -f "$TOKEN_CONFIG" ]]; then
      rm -f "$TOKEN_CONFIG"
    fi
  }
  trap cleanup EXIT

  if [[ -n "${HF_TOKEN:-}" ]]; then
    TOKEN_CONFIG=$(mktemp /tmp/g4-hf-curl.XXXXXX)
    chmod 600 "$TOKEN_CONFIG"
    printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" > "$TOKEN_CONFIG"
    CURL_ARGS+=(--config "$TOKEN_CONFIG")
  fi

  if ! curl "${CURL_ARGS[@]}" "$MODEL_URL"; then
    echo "g4 model download: download failed; the partial file was kept for resume" >&2
    echo "If access requires authentication, accept the publisher terms and set HF_TOKEN." >&2
    exit 1
  fi

  verify_checksum "$PARTIAL"
  mv "$PARTIAL" "$DESTINATION"
fi

mkdir -p "$(dirname "$MODEL_PATH_FILE")"
printf '%s\n' "$DESTINATION" > "$MODEL_PATH_FILE"
echo "Configured local model path in $MODEL_PATH_FILE"
echo "Next: make -j6 all test && ./bin/g4-inspect \"$DESTINATION\""
