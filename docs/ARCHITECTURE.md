<!-- Rewritten in 2026 from the upstream kimi-k3-in-c architecture documentation. -->
# Architecture

Gemma 4 Native C is a strict, low-memory execution engine for the text path of one model
contract: Gemma 4 26B-A4B instruction-tuned Q4_0 GGUF. It is not a compatibility layer
around the architecture that existed in the upstream repository.

## Model contract

The GGUF loader refuses to proceed unless its metadata matches all execution-relevant
invariants:

| Component | Contract |
| --- | --- |
| Decoder | 30 transformer layers, hidden width 2,816 |
| MoE | 128 routed experts, top 8 per token, expert width 704 |
| Dense branch | feed-forward width 2,112 |
| Attention | 16 query heads; local/global KV layouts validated per layer |
| Layer pattern | five 1,024-token sliding-window layers, then one global layer |
| Global/local RoPE | 512 / 256 dimensions with validated frequency bases |
| Tokenizer | Gemma 4 GGUF vocabulary, 262,144 entries and fixed special IDs |
| Output | tied Q6_K token embedding / vocabulary projection |
| Routed weights | packed Q4_0 expert matrices |

This strictness prevents a checkpoint that looks similar from being interpreted using
incorrect shapes or attention behavior.

## Execution flow

For each input token, the runtime performs:

1. Token embedding lookup and RMS normalization.
2. Incremental local or global causal attention using per-layer KV caches.
3. Dense feed-forward work required by the layer.
4. Expert router scoring and deterministic top-8 selection.
5. Retrieval of selected packed Q4_0 expert slices from cache or GGUF storage.
6. CPU or OpenCL routed-expert matmul and weighted aggregation.
7. Final normalization and Q6_K vocabulary projection for generated positions.
8. Greedy argmax token selection in the current CLI/API.

Prompt/control positions use the same model state but can skip the expensive vocabulary
projection until a next-token decision is required.

## Memory layout

The model is split by access behavior:

- about 0.905 GiB of non-expert trunk weights are resident;
- about 0.564 GiB of tied embeddings are resident;
- routed expert slices remain in the GGUF and are loaded only when selected;
- KV memory grows with the configured runtime context, not automatically to the
  checkpoint's published 262K ceiling;
- the expert cache is bounded independently and can be disabled.

This reduces RAM requirements by trading repeated storage reads for capacity. It does
not make all 26B parameters resident in 1.47 GiB.

## Expert cache

The cache uses a uniform number of slots per transformer layer and LRU replacement.
It stores the packed gate/up and down matrices for selected experts without expanding
the full expert bank. Defaults are:

- CPU backend: 128 MiB system-memory budget;
- GPU backend: 3,072 MiB VRAM budget;
- explicit zero: no cache, all selected experts read from storage.

A warm cache matters more than a cold single-token measurement because routing reuse
accumulates across steps.

## Hybrid NVIDIA OpenCL backend

The GPU backend dynamically loads `libOpenCL.so.1` and asks the installed OpenCL
provider for an NVIDIA device. It does not compile against CUDA or require a CUDA
toolkit.

Currently offloaded:

- routed Q4_0 expert matmuls;
- per-layer packed expert cache in VRAM.

Currently on CPU:

- embedding and Q6_K output projection;
- local/global attention and KV updates;
- dense branch, normalization, routing, and orchestration;
- tokenizer, chat formatting, GGUF parsing, and API handling.

Therefore `gpu-opencl` means real but partial GPU acceleration. `--device auto` attempts
this backend and falls back to CPU. `--device gpu` treats failure as an error.

## Context handling

Local attention layers use bounded 1,024-token rings. Global layers retain up to the
runtime `--ctx` value. Interactive chat monitors the largest KV cache and trims the
oldest entries before a new turn would exceed capacity. Absolute RoPE position continues
forward, while only recent KV entries remain addressable.

This rolling behavior keeps a session alive, but dropped early details are no longer
available to the model. `/clear` resets token/KV state and absolute position while
retaining loaded weights and the expert cache.

## Source map

| Path | Responsibility |
| --- | --- |
| `src/gemma4/g4_gguf.c` | Bounded GGUF metadata and tensor index |
| `src/gemma4/g4_config.c` | Exact 26B-A4B contract validation |
| `src/gemma4/g4_bind.c` | Tensor-name and shape binding |
| `src/gemma4/g4_store.c` | Resident tensors and selected expert reads |
| `src/gemma4/g4_ops.c` | CPU numeric kernels |
| `src/gemma4/g4_gpu_opencl.c` | Dynamic OpenCL expert execution/cache |
| `src/gemma4/g4_runtime.c` | Incremental layer graph, KV, profiling |
| `src/gemma4/g4_tokenizer.c` | GGUF-native tokenizer |
| `src/gemma4/g4_chat.c` | Canonical Gemma 4 chat turns |
| `src/cli/g4_run_tokens.c` | Interactive/prompt/token diagnostic CLI |
| `src/cli/g4_api.c` | Authenticated local HTTP API |

## Correctness boundary

Metadata validation, tensor binding, model-free kernels, tokenizer fixtures, rolling
context mechanics, CPU/GPU short-sequence token equality, and real chat smokes have
passed. Independent full-logit parity across representative prompts is still required
before claiming reference-equivalent inference.
