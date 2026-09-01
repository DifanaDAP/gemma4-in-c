<!-- Modified in 2026 from the upstream kimi-k3-in-c changelog. -->
# Changelog

All notable changes to Gemma 4 Native C are recorded here.

## Unreleased

### Added

- Exact Gemma 4 26B-A4B Q4_0 GGUF inspection and 658-tensor binding.
- Native tokenizer, canonical chat formatting, incremental greedy inference, and
  rolling KV context.
- CPU AVX2 kernels and an NVIDIA OpenCL hybrid backend with bounded expert caches.
- Interactive `/status`, `/clear`, and `/exit` commands plus a one-command `make chat`
  development path.
- Authenticated localhost OpenAI-compatible API.
- `.env`-driven `make api` and non-destructive `make api-key` shortcuts.
- Multi-stage API image, hardened Compose service, and optional NVIDIA device overlay.
- Model-free unit tests, CMake/CTest support, and reproducible benchmark tooling.
- Configurable native/Compose expert-cache policy, structured API request profiling,
  and a repeatable thread-by-cache benchmark sweep.
- Gemma-specific architecture, API, testing, performance, attribution, and publishing
  documentation.

### Removed

- The upstream architecture-specific model engine, checkpoint preparation tools,
  fixtures, technical report, benchmarks, and documentation.

### Changed

- Rebranded and substantially rewrote the repository for Gemma 4 26B-A4B.
- Preserved the original repository's Apache-2.0 attribution in `NOTICE` and
  `docs/ATTRIBUTION.md`.

## Upstream history

History before this rewrite belongs to
[`FareedKhan-dev/kimi-k3-in-c`](https://github.com/FareedKhan-dev/kimi-k3-in-c).
The rewrite started from commit `ff11dce858a2eb8a781224facdffd33a1fa48d25`.
