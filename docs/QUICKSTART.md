<!-- Rewritten in 2026 from the upstream kimi-k3-in-c quick start. See NOTICE. -->
# Gemma 4 Native C quick start

The runtime accepts only the text path of the Gemma 4 26B-A4B instruction-tuned Q4_0
GGUF contract. Other sizes and quantizations fail validation before weights are used.

## Requirements

- An x86-64 CPU with AVX2; the numeric kernels are not portable to ARM yet.
- Linux x86-64 is validated. Windows uses WSL2; macOS Intel is experimental and CPU-only.
- GCC or Clang with C99 and OpenMP.
- About 1.6 GiB free RAM for the cache-disabled runtime, plus KV context and OS needs.
- Fast local storage for the GGUF because uncached selected experts are read per token.
- Optional NVIDIA GPU and working OpenCL runtime; CUDA toolkit is not required.

Apple Silicon and native Windows/MSVC builds are not currently supported. Use an x86-64
Windows machine with WSL2; do not interpret the macOS instructions as ARM support.

### Ubuntu or Debian

```bash
sudo apt-get update
sudo apt-get install -y git build-essential libgomp1 curl openssl jq time
```

### Windows through WSL2

Run this once from an Administrator PowerShell and restart if requested:

```powershell
wsl --install -d Ubuntu
```

Then open Ubuntu and install the same Linux packages:

```bash
sudo apt-get update
sudo apt-get install -y git build-essential libgomp1 curl openssl jq time
```

Clone and store the model under the WSL filesystem (`~/...`), not `/mnt/c`, to avoid
slower repeated model reads. Windows applications can normally reach an API running in
WSL at `http://localhost:8080/v1`.

### macOS Intel

Install the Xcode Command Line Tools and [Homebrew](https://brew.sh/), then install
OpenMP. This path requires an Intel Mac with AVX2 and uses CPU inference only:

```bash
xcode-select --install
# Complete the Apple installer and Homebrew setup before continuing.
brew install libomp jq
```

Use `make -j"$(sysctl -n hw.logicalcpu)" all test` instead of the Linux `-j6` example if
desired. The Linux benchmark harness and NVIDIA OpenCL backend are not supported here.

## Build and weightless tests

Always enter the repository before running a Make target:

```bash
cd /path/to/gemma4-native-c
make doctor
make -j6 all test
```

Warnings from `make doctor` about an unconfigured model or API key are expected at this
stage. Missing compiler, OpenMP, Make, `curl`, or OpenSSL is an error. `make install` only
copies built binaries; it does not install dependencies or download model weights.

## Acquire and inspect the model

The official supported checkpoint is Google's
[`gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf),
file `gemma-4-26B_q4_0-it.gguf` (about 14.4 GB). Review the publisher terms first, then
run the explicit resumable download:

```bash
make model-download MODEL_DIR="$PWD/models"
MODEL=$(sed -n '1p' .g4-model)
./bin/g4-inspect "$MODEL"
```

The download is never triggered by a normal build, install, API start, or Docker build.
The helper resumes partial transfers and verifies the SHA-256 published with the file.
If access requires authentication after accepting the publisher terms, export
`HF_TOKEN` for the download command. For a manually acquired compatible file:

```bash
MODEL=/absolute/path/to/gemma-4-26B_q4_0-it.gguf
printf '%s\n' "$MODEL" > .g4-model
./bin/g4-inspect "$MODEL"
```

Do not continue unless the inspector ends with:

```text
Gemma 4 26B-A4B contract: PASS
tensor binding: PASS
```

The separate multimodal projection file from the model repository is not needed because
this runtime implements only the text path.

## Local API

The default native API reads `.g4-model`, creates its key outside the repository, and
binds only to localhost:

```bash
make api-key
make api
```

Client configuration:

```text
Provider : OpenAI-compatible / Custom OpenAI
Base URL : http://127.0.0.1:8080/v1
Model    : gemma-4-26b-a4b
API Key  : contents of ~/.config/g4/api.key
```

Use `.env.example` when custom model/key paths or tuning values are required. See
[API](API.md) for health checks, the complete request example, Docker, and security.

## Interactive chat

For the locally configured checkpoint:

```bash
make chat
```

For any compatible checkpoint path:

```bash
make chat G4_CHAT_MODEL="$MODEL"
```

To preserve the one-command shortcut on your machine, store the model path locally:

```bash
printf '%s\n' "$MODEL" > .g4-model
make chat
```

`.g4-model` is ignored by Git and must not be included in a public commit.

The equivalent manual invocation is:

```bash
OMP_NUM_THREADS=4 ./bin/g4-run "$MODEL" \
  --interactive \
  --device auto \
  --expert-cache-mb auto \
  --ctx 4096 \
  --max-tokens 1024 \
  --quiet
```

Commands inside chat:

| Command | Effect |
| --- | --- |
| `/status` | Show active context, backend, and effective expert-cache size |
| `/clear` | Reset conversation/KV state while keeping weights and expert cache loaded |
| `/exit` or `/quit` | Stop the process and release RAM/VRAM |

`--max-tokens` is a ceiling, not a requirement. Generation still stops when the model
emits the end-of-turn token. When context becomes full, the runner preserves recent
tokens and discards the oldest retained KV entries.

## Single prompt

```bash
OMP_NUM_THREADS=4 ./bin/g4-run "$MODEL" \
  --system "Jawab ringkas dalam bahasa Indonesia." \
  --prompt "Apa itu API?" \
  --device auto \
  --ctx 1024 \
  --max-tokens 128 \
  --quiet
```

Raw completion without the chat template:

```bash
./bin/g4-run "$MODEL" \
  --prompt "Once upon a time" --raw-prompt --max-tokens 8
```

## Memory and backend tuning

Automatic cache policy is 3,072 MiB when the GPU backend succeeds and 128 MiB on CPU.
The actual allocation is rounded to a uniform number of expert slots per layer.

```bash
# Force CPU and conserve system RAM.
OMP_NUM_THREADS=4 ./bin/g4-run "$MODEL" \
  --interactive --device cpu --expert-cache-mb 128 --ctx 1024

# Force NVIDIA OpenCL and reserve approximately 3 GiB VRAM for routed experts.
OMP_NUM_THREADS=4 ./bin/g4-run "$MODEL" \
  --interactive --device gpu --expert-cache-mb 3072 --ctx 4096

# Disable the expert cache; lowest memory, highest recurring storage traffic.
./bin/g4-run "$MODEL" \
  --prompt "Halo" --expert-cache-mb 0 --max-tokens 8
```

Use `--profile` for phase timings, storage bytes, and cache counts. Backend aliases
`gpu`, `opencl`, and `cuda` currently select the same OpenCL implementation; the word
`cuda` is only a CLI alias and does not mean a CUDA kernel is present.

The `.env`-driven `make chat`, `make api`, and Docker paths accept
`G4_EXPERT_CACHE_MB=auto|N`. API profiling is controlled separately with
`G4_PROFILE=0|1` so production-style runs do not pay profiling-clock overhead.

## Tokenizer diagnostics

```bash
./bin/g4-tokenize "$MODEL" "Halo dunia!"
./bin/g4-tokenize "$MODEL" "Halo dunia!" --chat
./bin/g4-run "$MODEL" --tokens 2 --max-tokens 1 --ctx 8 --show-token-ids
```

## Common problems

| Symptom | Meaning / action |
| --- | --- |
| `No rule to make target` | Run `cd /path/to/gemma4-native-c` first |
| `checkpoint architecture is not gemma4` | The file is not the required Gemma 4 GGUF |
| Contract or tensor binding fails | Do not run it; the layout is unsupported |
| Backend prints `cpu-avx2` | OpenCL was unavailable or rejected; inspect driver/runtime |
| Backend prints `gpu-opencl` | Routed expert compute and cache are using the GPU |
| Desktop swaps or freezes | Reduce context/cache and ensure only one model process is active |
| Response is slow initially | Resident loading and a cold expert cache are expected first-run costs |

On NVIDIA, verify the driver and device nodes before blaming the runtime:

```bash
nvidia-smi
ls -l /dev/nvidia*
```

If the kernel modules are loaded but `/dev/nvidia*` is missing, Ubuntu systems with
`nvidia-modprobe` installed can recreate the nodes with:

```bash
sudo nvidia-modprobe -u -c=0
nvidia-smi
```

Do not remove driver packages merely because the OpenCL backend falls back; first record
the driver/module/device-node state.

See [Architecture](ARCHITECTURE.md), [Performance](PERFORMANCE.md), and
[Testing](TESTING.md) for the exact support and evidence boundaries.
