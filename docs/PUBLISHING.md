# Publishing this derivative

The source can be published as an Apache-2.0 derivative when its attribution and license
requirements are preserved. The model file should remain outside the Git repository.

## Before creating the public repository

1. Choose a Gemma-specific name such as `gemma4-native-c`. Do not publish under a name
   that implies it is the original upstream repository.
2. Keep `LICENSE`, `NOTICE`, `docs/ATTRIBUTION.md`, and modification notices intact.
3. Keep all `*.gguf`, model blobs, API keys, benchmark dumps, and private machine paths
   out of Git.
4. Run the full model-free suite and a real-checkpoint inspector/chat smoke.
5. Review `git status`, `git diff --check`, and `git ls-files` before the first push.
6. Describe the project as experimental and do not claim independent full parity yet.

## Recommended remote layout

The current checkout may still call the original repository `origin`. After creating a
new empty repository in your own account, preserve the original as `upstream` and use
your repository as `origin`:

```bash
git remote rename origin upstream
git remote add origin https://github.com/YOUR-ACCOUNT/gemma4-native-c.git
git remote -v
```

These commands are examples; replace the URL and run them only after the destination
repository exists.

## Suggested public description

> Experimental low-memory C99 inference for the text path of Gemma 4 26B-A4B Q4_0
> GGUF, with CPU AVX2 and hybrid NVIDIA OpenCL expert acceleration. Substantially
> rewritten from FareedKhan-dev/kimi-k3-in-c under Apache-2.0.

## Release checklist

- [ ] Repository name and About text say Gemma 4 26B-A4B, not 31B.
- [ ] Original repository URL and base commit appear in README, NOTICE, and attribution.
- [ ] No weights, keys, tokens, personal paths, or generated benchmark data are tracked.
- [ ] `.env` is ignored and only `.env.example` is tracked.
- [ ] Docker mounts the model and API key read-only; neither is copied into the image.
- [ ] `make -j6 all test` passes from a clean build.
- [ ] CMake build and all CTest tests pass.
- [ ] The exact real model reports contract and tensor-binding PASS.
- [ ] README limitations match the implementation.
- [ ] Security reporting is configured on the new GitHub repository.
- [ ] First release notes identify the derivative rewrite and remaining parity gap.

## Weights and releases

Link users to the official model publisher instead of bundling a local Ollama blob. If
you later redistribute a quantized model, audit the exact model license, source model,
quantizer attribution, and required notices as a separate release decision.
