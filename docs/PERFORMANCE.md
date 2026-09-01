<!-- Rewritten in 2026 from the upstream kimi-k3-in-c performance documentation. -->
# Performance and benchmarking

Performance comparisons must use the same GGUF, prompt or token IDs, context, generated
token count, thread count, and cache policy. Loading successfully is not a benchmark.

## Reproducible native baseline

```bash
cd /path/to/gemma4-native-c
MODEL=/path/to/gemma-4-26B-A4B-it-q4_0.gguf
make g4-bench MODEL="$MODEL"
```

The default protocol runs three repetitions with four CPU threads, context 8, cache
disabled, token ID 2 as input, and one output token. JSONL results are written to
`build/benchmarks/g4-native-baseline.jsonl`.

Explicit overrides:

```bash
RUNS=5 THREADS=4 CTX=8 CACHE_MB=0 TOKENS=2 DEVICE=cpu \
  bash benchmarks/g4-native-baseline.sh "$MODEL" /tmp/g4-cpu.jsonl
```

## Thread and cache sweep

Use the sweep only on an otherwise idle machine with stable swap and storage state:

```bash
cd /path/to/gemma4-native-c
THREAD_SET="1 2 4 6" CACHE_SET="0 128 256 512" RUNS=3 \
  make g4-sweep MODEL="$MODEL" DEVICE=cpu
```

The combined JSONL output is written to
`build/benchmarks/g4-native-sweep.jsonl`. Each record includes the selected sweep thread
and cache values. Reduce the sets for a quick diagnostic; do not compare a swapping run
against a clean run.

For end-to-end API timing, set `G4_PROFILE=1`. The server writes a JSON record per
successful request with wall time, phase totals, seconds per step, expert GiB read, and
cache hit/miss counts. Keep profiling disabled for final throughput measurements after
the bottleneck has been identified.

The harness refuses to run while another `g4-run` or `llama-server` process is active.
It does not stop services, clear page cache/swap, or change CPU policy. Results therefore
label cache state as uncontrolled. Report median and spread; do not select only the
fastest repetition.

## Required comparison evidence

| Provider | Device | Evidence |
| --- | --- | --- |
| Native G4 | CPU | Profile, token IDs, thread/cache settings |
| Native G4 | NVIDIA OpenCL | Profile, CPU token comparison, cache counts, VRAM process |
| Ollama | CPU/GPU | Server log proving selected backend and exact model |
| llama.cpp | CPU | Version, build flags, exact-model benchmark output |
| llama.cpp | GPU | Accelerator build flags and offloaded-layer/VRAM evidence |

Chat/API measurements form a separate test class from token-ID kernel diagnostics.
Record cold load, prompt processing, and steady decode independently.

## Local GTX 1060 result

Measured on 2026-08-26 with four CPU threads and the same local Q4_0 checkpoint:

| Diagnostic | CPU AVX2 | GTX 1060 + VRAM cache | Comparison |
| --- | ---: | ---: | --- |
| One token, cache cold | 2.806 s/step | 2.611 s/step | same token `236770` |
| Three generated tokens | 2.340 s/step | 2.186 s/step | same token sequence |
| Eight repeated input steps | 1.688 s/step | 1.237 s/step | GPU 26.7% faster |

The eight-step GPU run recorded 1,680 hits and 240 misses in an effective 3,062.8 MiB
VRAM cache. The 128 MiB CPU cache recorded 210 hits and 1,710 misses. The advantage grew
after warm-up because more selected packed experts were reused from VRAM.

These are local, uncontrolled-page-cache results and are not portable hardware claims.
Independent full numeric parity also remains open, so the matching short greedy sequences
are useful evidence but not a complete correctness proof.

## Why official memory tables look larger

Google's published estimate for the 26B-A4B Q4_0 model is about 14.4 GB when loaded in
the conventional fully resident way. This engine instead keeps roughly 1.47 GiB resident
and streams routed experts, so it trades storage bandwidth and token latency for a lower
RAM floor. The complete GGUF still exists on disk and selected weights are repeatedly
read unless cached.

## Current comparison status

- Native CPU and OpenCL paths have been measured on the local GTX 1060 host.
- The previously installed Ollama build rejected the `gemma4` GGUF architecture, which
  was a compatibility result rather than a speed result.
- A llama.cpp CPU attempt on the 8 GB host caused heavy swap/I/O pressure and was stopped
  instead of reporting a thrashing machine as a valid benchmark.

Versions change. Re-check current Ollama/llama.cpp support before publishing a new
cross-engine comparison.

## Performance gates

- Repeated deterministic token sequences must remain unchanged for an optimization.
- CPU median should not regress by more than 5 percent without an explained trade-off.
- A GPU path should beat CPU steady decoding by at least 20 percent before becoming the
  automatic preference for a tested device class.
- Swap must not grow during the measured steady section.
- Peak RAM, peak VRAM, cache policy, storage state, and backend must accompany timing.
