#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reproducible Gemma 4 native baseline. Writes one metadata record followed by one
# JSON record per run; it never drops caches or stops user processes.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 MODEL.gguf [OUTPUT.jsonl]" >&2
  exit 2
fi

MODEL=$1
OUTPUT=${2:-build/benchmarks/g4-native-baseline.jsonl}
RUNS=${RUNS:-3}
THREADS=${THREADS:-4}
CTX=${CTX:-8}
CACHE_MB=${CACHE_MB:-0}
TOKENS=${TOKENS:-2}
DEVICE=${DEVICE:-cpu}

for tool in jq /usr/bin/time; do
  command -v "$tool" >/dev/null || {
    echo "g4 baseline: required tool is missing: $tool" >&2
    exit 1
  }
done
[[ -r "$MODEL" ]] || { echo "g4 baseline: model is not readable: $MODEL" >&2; exit 1; }
[[ -x ./bin/g4-run ]] || { echo "g4 baseline: build ./bin/g4-run first" >&2; exit 1; }
[[ "$RUNS" =~ ^[1-9][0-9]*$ ]] || { echo "g4 baseline: RUNS must be positive" >&2; exit 2; }

if pgrep -x g4-run >/dev/null || pgrep -x llama-server >/dev/null; then
  echo "g4 baseline: another inference engine is active; refusing a contaminated run" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT")"
TEMP_DIR=$(mktemp -d /tmp/g4-native-baseline.XXXXXX)
trap 'rm -rf "$TEMP_DIR"' EXIT

jq -cn \
  --arg type metadata \
  --arg timestamp "$(date --iso-8601=seconds)" \
  --arg model "$MODEL" \
  --arg kernel "$(uname -r)" \
  --arg cpu "$(lscpu | sed -n 's/^Model name:[[:space:]]*//p')" \
  --argjson runs "$RUNS" --argjson threads "$THREADS" \
  --argjson ctx "$CTX" --argjson cache_mb "$CACHE_MB" \
  --arg device "$DEVICE" \
  '{type:$type,timestamp:$timestamp,model:$model,kernel:$kernel,cpu:$cpu,
    runs:$runs,threads:$threads,ctx:$ctx,expert_cache_mb:$cache_mb,
    device:$device,cache_state:"not-controlled"}' > "$OUTPUT"

for ((run = 1; run <= RUNS; run++)); do
  STDERR_FILE="$TEMP_DIR/stderr.$run"
  STDOUT_FILE="$TEMP_DIR/stdout.$run"
  TIME_FILE="$TEMP_DIR/time.$run"
  OMP_NUM_THREADS=$THREADS /usr/bin/time \
    -f 'wall_seconds=%e\nmax_rss_kb=%M' -o "$TIME_FILE" \
    ./bin/g4-run "$MODEL" --tokens "$TOKENS" --max-tokens 1 --ctx "$CTX" \
      --expert-cache-mb "$CACHE_MB" --device "$DEVICE" --profile --quiet \
      >"$STDOUT_FILE" 2>"$STDERR_FILE"

  load_seconds=$(sed -n 's/.* in \([0-9.]*\) s;.*/\1/p' "$STDERR_FILE" | head -n 1)
  step_seconds=$(sed -n 's/.*steps, \([0-9.]*\) s\/step).*/\1/p' "$STDERR_FILE" | head -n 1)
  expert_io_seconds=$(awk '/expert I\/O/{print $3; exit}' "$STDERR_FILE")
  expert_gib=$(sed -n 's/.*expert I\/O.*(\([0-9.]*\) GiB.*/\1/p' "$STDERR_FILE" | head -n 1)
  cache_counts=$(sed -n 's/.*GiB, \([0-9]*\) hit\/\([0-9]*\) miss).*/\1 \2/p' "$STDERR_FILE" | head -n 1)
  token_id=$(sed -n 's/generated token ids: \[\([0-9]*\)\]/\1/p' "$STDERR_FILE" | head -n 1)
  wall_seconds=$(sed -n 's/^wall_seconds=//p' "$TIME_FILE")
  max_rss_kb=$(sed -n 's/^max_rss_kb=//p' "$TIME_FILE")
  read -r cache_hits cache_misses <<<"$cache_counts"

  jq -cn --arg type run --arg provider "native-$DEVICE" \
    --argjson run "$run" --argjson load_seconds "$load_seconds" \
    --argjson step_seconds "$step_seconds" --argjson wall_seconds "$wall_seconds" \
    --argjson max_rss_kb "$max_rss_kb" \
    --argjson expert_io_seconds "$expert_io_seconds" --argjson expert_gib "$expert_gib" \
    --argjson cache_hits "$cache_hits" --argjson cache_misses "$cache_misses" \
    --argjson token_id "$token_id" \
    '{type:$type,provider:$provider,run:$run,load_seconds:$load_seconds,
      step_seconds:$step_seconds,wall_seconds:$wall_seconds,max_rss_kb:$max_rss_kb,
      expert_io_seconds:$expert_io_seconds,expert_gib:$expert_gib,
      cache_hits:$cache_hits,cache_misses:$cache_misses,token_id:$token_id}' \
    >> "$OUTPUT"
done

echo "wrote $OUTPUT"
