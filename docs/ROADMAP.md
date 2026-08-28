<!-- Rewritten in 2026 from the upstream kimi-k3-in-c roadmap. See NOTICE. -->
# Roadmap

The priority order is correctness first, then latency, then broader compatibility.

## Implemented

- Strict Gemma 4 26B-A4B Q4_0 GGUF metadata and tensor validation.
- Text tokenizer and canonical system/user/assistant chat formatting.
- Incremental greedy decode with local/global KV caches.
- Rolling interactive context and persistent resident weights/expert cache.
- CPU AVX2 kernels with a storage-streamed expert path.
- NVIDIA OpenCL routed-expert compute and bounded VRAM cache.
- Interactive runner, inspector, tokenizer diagnostic, and authenticated local API.
- Model-free tests, CMake, CI, and reproducible benchmark harness.

## Correctness release gates

- Compare per-layer checkpoints and final logits against an independent implementation.
- Expand adversarial GGUF shape/offset/overflow fixtures.
- Add tokenizer parity fixtures derived from the official processor behavior.
- Run ASan/UBSan and fuzz campaigns over GGUF, tokenizer metadata, JSON, and HTTP input.
- Publish a reproducible correctness report tied to a model hash and source commit.

## Performance work

- Batch storage reads for routed experts and overlap I/O with available compute.
- Offload attention and Q6_K output projection where it improves end-to-end latency.
- Add a native CUDA backend only if it materially beats OpenCL on supported NVIDIA GPUs.
- Evaluate memory-mapped/direct-I/O policies without hiding cold-start costs.
- Investigate official multi-token-prediction draft support after base parity is proven.

## Product/API work

- Sampling controls with deterministic seeds and tested numeric behavior.
- SSE streaming and cancellation.
- Request queueing, concurrency isolation, and explicit resource limits.
- Portable model configuration instead of one hard-coded architecture contract.
- Vision support only as a separately validated execution path.

## Explicit non-claims

Until the corresponding gates pass, the project does not claim:

- reference-equivalent full-model logits;
- support for Gemma 4 31B, 12B, E4B, E2B, or arbitrary GGUF files;
- a full OpenAI API replacement;
- production-safe public serving;
- full-model GPU offload.
