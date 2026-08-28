<!-- Modified in 2026 from the upstream kimi-k3-in-c contribution guide. -->
# Contributing

Gemma 4 Native C deliberately supports one strict model contract. Changes that silently
broaden or approximate that contract will not be accepted.

## Development gates

Run the model-free checks before submitting a change:

```bash
make -j6 all test
cmake -S . -B build-cmake -DG4_NATIVE_ARCH=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j6
ctest --test-dir build-cmake --output-on-failure
git diff --check
```

Changes involving a real checkpoint must also record:

- the exact model identity and GGUF metadata contract;
- CPU and GPU token sequences for deterministic comparison;
- phase timings, expert-cache hits/misses, bytes read, and VRAM evidence;
- what was independently proven and what remains experimental.

Plausible text is not numeric correctness evidence. Kernel changes need focused fixtures
and before/after profiles. GPU changes must retain the CPU fallback.

## Style

- C99/gnu99, four-space indentation, warnings enabled.
- Keep `-ffp-contract=off` unless tests establish a new numeric contract.
- Bound all allocations derived from GGUF, JSON, network, or command-line input.
- Never commit weights, API keys, tokens, local model paths, or benchmark output that
  leaks machine/user information.
- Add an SPDX header to new C files.

## Attribution

Do not remove `LICENSE`, `NOTICE`, upstream copyright notices, or the modification
history in `docs/ATTRIBUTION.md`. See [Publishing](docs/PUBLISHING.md) before creating a
new public repository.
