#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Compare thread/cache combinations using the reproducible one-token baseline.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 MODEL.gguf [OUTPUT.jsonl]" >&2
  exit 2
fi

MODEL=$1
OUTPUT=${2:-build/benchmarks/g4-native-sweep.jsonl}
THREAD_SET=${THREAD_SET:-"1 2 4 6"}
CACHE_SET=${CACHE_SET:-"0 128 256 512"}
RUNS=${RUNS:-3}
DEVICE=${DEVICE:-cpu}
CTX=${CTX:-8}
TOKENS=${TOKENS:-2}

[[ -r "$MODEL" ]] || { echo "g4 sweep: model is not readable: $MODEL" >&2; exit 1; }
[[ -x ./benchmarks/g4-native-baseline.sh ]] || {
  echo "g4 sweep: baseline harness is not executable" >&2
  exit 1
}

mkdir -p "$(dirname "$OUTPUT")"
TEMP_DIR=$(mktemp -d /tmp/g4-native-sweep.XXXXXX)
trap 'rm -rf "$TEMP_DIR"' EXIT
: > "$OUTPUT"

for threads in $THREAD_SET; do
  for cache_mb in $CACHE_SET; do
    case "$threads:$cache_mb" in
      *[!0-9:]*) echo "g4 sweep: thread/cache sets must contain integers" >&2; exit 2 ;;
    esac
    PART="$TEMP_DIR/threads-${threads}-cache-${cache_mb}.jsonl"
    RUNS=$RUNS THREADS=$threads CTX=$CTX CACHE_MB=$cache_mb TOKENS=$TOKENS \
      DEVICE=$DEVICE ./benchmarks/g4-native-baseline.sh "$MODEL" "$PART"
    jq -c --arg sweep_threads "$threads" --arg sweep_cache_mb "$cache_mb" \
      '. + {sweep_threads:($sweep_threads|tonumber),
             sweep_cache_mb:($sweep_cache_mb|tonumber)}' "$PART" >> "$OUTPUT"
  done
done

echo "wrote $OUTPUT"
