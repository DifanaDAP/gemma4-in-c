<!-- Rewritten in 2026 from the upstream kimi-k3-in-c testing guide. See NOTICE. -->
# Testing

Gemma 4 Native C separates model-free structural tests from real-checkpoint evidence.
Both matter, but they prove different things.

## Model-free suite

```bash
cd /path/to/gemma4-native-c
make -j6 all test
```

The six generated-fixture tests cover:

| Test | Main contract |
| --- | --- |
| `test_g4_backend` | Device-name parsing and backend selection behavior |
| `test_g4_config` | Exact 30-layer 26B-A4B architecture invariants |
| `test_g4_context` | KV count and rolling-context trimming |
| `test_g4_gguf` | Bounded GGUF metadata/tensor parsing |
| `test_g4_ops` | Core numeric kernels and quantized formats |
| `test_g4_tokenizer` | Vocabulary loading, encoding, and decoding fixtures |

The tests synthesize their files at runtime and require no downloaded weights.

## Independent build path

```bash
cmake -S . -B build-cmake -DG4_NATIVE_ARCH=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j6
ctest --test-dir build-cmake --output-on-failure
```

Before publishing:

```bash
make ARCH= \
  CFLAGS="-O2 -std=gnu99 -Wall -Wextra -Wpointer-arith -Wshadow -Wvla \
  -Wno-unused-parameter -Werror -fopenmp -ffp-contract=off" \
  all test
shellcheck -S warning benchmarks/g4-native-baseline.sh
git diff --check
```

CI runs GCC, Clang, CMake/CTest, warnings-as-errors, and ShellCheck. It does not download
or execute the 26B model.

## Real-model gates

Set the exact checkpoint path and inspect it first:

```bash
MODEL=/path/to/gemma-4-26B-A4B-it-q4_0.gguf
./bin/g4-inspect "$MODEL"
```

Required evidence for a runtime change:

1. Architecture contract and all tensor bindings pass.
2. A fixed token-ID prompt emits the expected deterministic CPU sequence.
3. GPU emits the same short sequence when GPU code was touched.
4. Canonical single-turn and multi-turn chat produce structurally valid output.
5. `/status`, rolling context, `/clear`, and exit work without reloading/crashing.
6. Profiling reports sensible cache reads/hits and the actual selected backend.
7. RAM/VRAM returns after the process exits.

## What is already validated

- The exact local checkpoint binds 658 required tensors.
- Native tokenizer IDs matched reference output for ASCII, Indonesian, accents, CJK,
  emoji, newlines, and canonical chat envelopes.
- CPU and OpenCL produced matching one-token and three-token diagnostic sequences.
- A real two-turn chat preserved KV/runtime state without reloading weights.
- The GTX 1060 backend reported `gpu-opencl`, allocated its expert cache in VRAM, and
  released it at exit.

## What is not yet proven

Plausible answers and a few matching greedy tokens are insufficient to prove a full
transformer implementation. A release-quality correctness claim still needs independent
reference logits at multiple layer boundaries and final output across varied prompts,
positions, local/global attention layers, and expert routes.
