<!--
Modified in 2026 from FareedKhan-dev/kimi-k3-in-c at commit
ff11dce858a2eb8a781224facdffd33a1fa48d25. See NOTICE and docs/ATTRIBUTION.md.
-->
# Gemma 4 Native C

Low-memory, text-only inference for **Gemma 4 26B-A4B** Q4_0 GGUF models in C99.
The engine keeps about 1.47 GiB of non-expert weights resident, streams selected
Mixture-of-Experts weights from storage, and optionally accelerates routed expert
matmuls with an NVIDIA OpenCL GPU cache.

> Experimental: the real model runs and produces useful chat output, but independent
> full-logit parity has not yet been established. This is not a universal GGUF runtime.

## Exact model target

This project targets the 26B-A4B MoE member of the Gemma 4 family, **not the dense 31B
model**. Its validated execution contract is:

| Property | Required value |
| --- | ---: |
| Total / active parameters | about 26B / 4B per token |
| Transformer layers | 30 |
| Hidden width | 2,816 |
| Routed experts | 128 total, top 8 active |
| Expert feed-forward width | 704 |
| Attention pattern | five local layers, then one global layer |
| Sliding window | 1,024 tokens |
| Published context ceiling | 262,144 tokens |
| Vocabulary | 262,144 tokens |
| Supported model data | text path from the Q4_0 GGUF contract |

Other Gemma sizes, layouts, and quantizations are rejected rather than guessed. Vision,
audio, speculative decoding, sampling, and training are not implemented.

## One-command chat

The local machine is already configured for this shortcut:

```bash
make chat
```

It builds `g4-run`, loads the configured GGUF, selects NVIDIA OpenCL when available
with CPU fallback, uses context 4,096, and permits up to 1,024 generated tokens per
answer. Interactive commands are `/status`, `/clear`, and `/exit`. A full context rolls
forward by dropping the oldest tokens instead of terminating the conversation.

To use another checkpoint without editing the Makefile:

```bash
make chat G4_CHAT_MODEL=/path/to/gemma-4-26B-A4B-it-q4_0.gguf
```

For a persistent machine-local shortcut, put only the model path on the first line of
`.g4-model`; that file is ignored by Git.

## Build, inspect, and test

```bash
make -j6 all
make test

MODEL=/path/to/gemma-4-26B-A4B-it-q4_0.gguf
./bin/g4-inspect "$MODEL"
```

The inspector must report both `Gemma 4 26B-A4B contract: PASS` and
`tensor binding: PASS` before inference. Unit tests build synthetic fixtures and do not
need model weights.

CMake is also supported:

```bash
cmake -S . -B build-cmake -DG4_NATIVE_ARCH=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j6
ctest --test-dir build-cmake --output-on-failure
```

## CPU and GPU execution

`--device auto` attempts the OpenCL backend, then falls back to CPU. On NVIDIA,
`gpu-opencl` means actual GPU compute through the OpenCL runtime installed with the
driver; a CUDA toolkit is not required. The backend is hybrid:

- routed Q4_0 expert matmuls and the expert cache run on the GPU;
- attention, routing, dense operations, and the Q6_K vocabulary projection remain on
  the CPU;
- missing or failed GPU initialization falls back safely when `auto` is selected.

```bash
OMP_NUM_THREADS=4 ./bin/g4-run "$MODEL" \
  --interactive --device auto --ctx 4096 --max-tokens 1024 --quiet

OMP_NUM_THREADS=4 ./bin/g4-run "$MODEL" \
  --interactive --device cpu --expert-cache-mb 128
```

The local GTX 1060 6 GB validation measured 1.237 seconds/step after cache warm-up,
versus 1.688 seconds/step on CPU in the same eight-step diagnostic. This is machine-local
evidence, not a general throughput promise. See [performance](docs/PERFORMANCE.md).

## Local API

`g4-api` provides a minimal authenticated, localhost-only, OpenAI-compatible
chat-completions endpoint:

```bash
cp .env.example .env
# Edit the absolute model and key-file paths once.
make api-key
make api
```

Set `G4_PROFILE=1` for per-request phase timing and use
`G4_EXPERT_CACHE_MB=auto|N` to compare cache budgets without changing commands.

It is serial, greedy-only, and non-streaming. Read [API.md](docs/API.md) before exposing
it to another application.

Optional Docker deployment uses the same `.env` and read-only model/key mounts:

```bash
make docker-api       # CPU or automatic fallback
make docker-api-gpu   # inject NVIDIA devices, then auto-select OpenCL
```

Docker is a packaging option, not a speed optimization. Native `make api` remains the
simplest path for local GPU development.

## Documentation

| Document | Contents |
| --- | --- |
| [Quick start](docs/QUICKSTART.md) | Build, inspect, chat, and common tuning |
| [Architecture](docs/ARCHITECTURE.md) | Gemma 4 26B-A4B contract and runtime data flow |
| [API](docs/API.md) | Key creation, server startup, request contract |
| [Performance](docs/PERFORMANCE.md) | Measurement protocol and local GTX 1060 evidence |
| [Testing](docs/TESTING.md) | Weightless tests and real-model validation gates |
| [Roadmap](docs/ROADMAP.md) | Implemented features and remaining correctness work |
| [Attribution](docs/ATTRIBUTION.md) | Original repository, modifications, and licenses |
| [Publishing](docs/PUBLISHING.md) | Safe checklist for releasing a derivative repository |

## Origin and license

This is a substantially rewritten derivative of
[`FareedKhan-dev/kimi-k3-in-c`](https://github.com/FareedKhan-dev/kimi-k3-in-c),
based on commit `ff11dce858a2eb8a781224facdffd33a1fa48d25`. The original
architecture-specific engine, documentation, fixtures, and model tooling were removed;
the current runtime is for Gemma 4 26B-A4B. The upstream project and this derivative are
licensed under Apache-2.0.

The repository contains no model weights. Gemma 4 weights are distributed separately
by Google under Apache-2.0; verify the terms attached to the exact checkpoint you obtain.
Gemma is a trademark of Google. This project is not affiliated with or endorsed by
Google, Google DeepMind, Moonshot AI, Fareed Khan, or the upstream contributors.

See [LICENSE](LICENSE), [NOTICE](NOTICE), and [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md).
