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

## Install and build

The inference kernels currently require an x86-64 CPU with AVX2. Platform status:

| Host | Installation path | Status |
| --- | --- | --- |
| Ubuntu/Debian x86-64 | Native | Validated |
| Windows 10/11 x86-64 | WSL2 with Ubuntu | Supported Linux path |
| macOS Intel x86-64 with AVX2 | Native, CPU only | Experimental; not CI-validated |
| macOS Apple Silicon | None yet | Unsupported; ARM/NEON kernels are not implemented |
| Windows native PowerShell/MSVC | None | Unsupported; use WSL2 |

### Ubuntu or Debian

A fresh machine needs a C compiler, GNU Make, OpenMP, `curl`, OpenSSL, and a SHA-256
tool. `jq` and `/usr/bin/time` are used by the benchmark tools:

```bash
sudo apt-get update
sudo apt-get install -y git build-essential libgomp1 curl openssl jq time

git clone https://github.com/DifanaDAP/gemma4-in-c.git
cd gemma4-in-c
make doctor
make -j6 all test
```

### Windows 10 or 11

Native Windows builds are not supported because the model reader and API use POSIX file
and socket interfaces. Open PowerShell as Administrator, install WSL2 with Ubuntu, and
restart when Windows requests it:

```powershell
wsl --install -d Ubuntu
```

Open the Ubuntu terminal and run:

```bash
sudo apt-get update
sudo apt-get install -y git build-essential libgomp1 curl openssl jq time

git clone https://github.com/DifanaDAP/gemma4-in-c.git
cd gemma4-in-c
make doctor
make -j6 all test
```

Keep the repository and 14.4 GB model under the WSL Linux filesystem, such as
`~/gemma4-in-c`, rather than `/mnt/c`, because inference repeatedly reads expert weights.
The API started inside WSL is normally reachable from Windows applications through
`http://localhost:8080/v1`.

### macOS Intel

Only Intel Macs with AVX2 are currently eligible. Apple Silicon (`arm64`) is rejected by
`make doctor` because the runtime still uses x86 AVX2 kernels. Install Apple's Command
Line Tools and [Homebrew](https://brew.sh/), then:

```bash
xcode-select --install
# Complete the Apple installer and Homebrew setup before continuing.
brew install libomp jq

git clone https://github.com/DifanaDAP/gemma4-in-c.git
cd gemma4-in-c
make doctor
make -j"$(sysctl -n hw.logicalcpu)" all test
```

The native macOS path is CPU-only and experimental. The NVIDIA OpenCL backend, Linux
benchmark harness, and Linux Docker image are not claimed to work on macOS.

`make doctor` reports missing core dependencies and the status of the optional model,
API key, Docker, NVIDIA, and OpenCL paths. Warnings about a model or API key are expected
before those steps are configured. Unit tests use synthetic fixtures and require no
model weights.

`make install` is optional. It copies the four compiled command-line programs to
`PREFIX` (default `/usr/local`); it does not install dependencies or download weights.
CMake is also supported:

```bash
cmake -S . -B build-cmake -DG4_NATIVE_ARCH=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j6
ctest --test-dir build-cmake --output-on-failure
```

## Download and validate the model

Model download is deliberately separate from build and install. The official Google
checkpoint used by this runtime is
[`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf),
file `gemma-4-26B_q4_0-it.gguf` (about 14.4 GB).

Review the publisher's model card and license, then start the explicit resumable
download:

```bash
make model-download MODEL_DIR="$PWD/models"
```

This is never run by `make`, `make install`, or a Docker build. The helper resumes partial
transfers, verifies the publisher's SHA-256, and stores only the final absolute model
path in the Git-ignored `.g4-model` file. If Hugging Face requires an authenticated
request after accepting the publisher terms, export `HF_TOKEN` only for the download
command; the token is not written to the repository.

To use a model acquired another way:

```bash
MODEL=/absolute/path/to/gemma-4-26B_q4_0-it.gguf
printf '%s\n' "$MODEL" > .g4-model
```

Validate before inference:

```bash
MODEL=$(sed -n '1p' .g4-model)
./bin/g4-inspect "$MODEL"
```

Do not continue unless the inspector reports both `Gemma 4 26B-A4B contract: PASS` and
`tensor binding: PASS`. Other sizes, layouts, and quantizations are rejected rather than
guessed. The runtime implements only the model's text path; the separate multimodal
projection file is not used.

## Start the local API

After the model is configured, the shortest localhost API setup is:

```bash
make api-key
make api
```

The defaults read the model from `.g4-model`, store a mode-0600 key at
`~/.config/g4/api.key`, and listen only on `127.0.0.1:8080`. For custom paths or tuning,
copy `.env.example` to `.env`, set absolute host paths, and then run the same commands.
Never put the API key value in `.env`.

Third-party client settings:

```text
Provider : OpenAI-compatible / Custom OpenAI
Base URL : http://127.0.0.1:8080/v1
Model    : gemma-4-26b-a4b
API Key  : contents of G4_API_KEY_FILE
```

Verify health, authentication, model discovery, and chat:

```bash
curl http://127.0.0.1:8080/health

API_KEY=$(sed -n '1p' ~/.config/g4/api.key)
curl http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer $API_KEY"

curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gemma-4-26b-a4b",
    "messages": [{"role": "user", "content": "Jelaskan API secara singkat."}],
    "temperature": 0,
    "max_tokens": 128,
    "stream": false
  }'
```

The API is serial, greedy-only, and non-streaming. Set `G4_PROFILE=1` for per-request
phase timing and use `G4_EXPERT_CACHE_MB=auto|N` to compare cache budgets. Read
[API.md](docs/API.md) for the full request and security contract before exposing it to
another application.

## Interactive chat

```bash
make chat
```

It builds `g4-run`, loads the configured GGUF, selects NVIDIA OpenCL when available with
CPU fallback, uses context 4,096, and permits up to 1,024 generated tokens per answer.
Interactive commands are `/status`, `/clear`, and `/exit`. To use another checkpoint
without changing `.g4-model`:

```bash
make chat G4_CHAT_MODEL=/absolute/path/to/gemma-4-26B_q4_0-it.gguf
```

## CPU, GPU, and Docker execution

`--device auto` attempts the OpenCL backend, then falls back to CPU. On NVIDIA,
`gpu-opencl` in the runtime log means actual GPU compute; a visible device alone is not
proof that the GPU backend was selected. The backend is hybrid:

- routed Q4_0 expert matmuls and the expert cache run on the GPU;
- attention, routing, dense operations, and the Q6_K vocabulary projection remain on
  the CPU;
- missing or failed GPU initialization falls back safely when `auto` is selected.

Optional Docker deployment requires `.env` because Compose bind-mounts the absolute
host model and key paths read-only:

```bash
cp .env.example .env
# Set G4_MODEL and G4_API_KEY_FILE to existing absolute host paths.
make docker-api       # CPU or automatic fallback
make docker-api-gpu   # inject NVIDIA devices, then auto-select OpenCL
```

Docker is a packaging option, not a speed optimization. Native `make api` remains the
simplest path for local GPU development. The local GTX 1060 6 GB validation measured
1.237 seconds/step after cache warm-up, versus 1.688 seconds/step on CPU in the same
eight-step diagnostic. This is machine-local evidence, not a general throughput promise.
See [performance](docs/PERFORMANCE.md).

## Documentation

| Document | Contents |
| --- | --- |
| [Quick start](docs/QUICKSTART.md) | Install, download, inspect, start API/chat, and tune |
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
