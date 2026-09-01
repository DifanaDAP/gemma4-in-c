# Attribution and derivative history

Gemma 4 Native C is a substantially modified derivative of the public repository:

- Original project: [`FareedKhan-dev/kimi-k3-in-c`](https://github.com/FareedKhan-dev/kimi-k3-in-c)
- Original copyright: `Copyright 2026 the kimi-k3-in-c authors`
- Base commit: `ff11dce858a2eb8a781224facdffd33a1fa48d25`
- Base commit author: Fareed Khan
- Upstream license: Apache License 2.0

This attribution documents provenance. It does not imply that the original author or
contributors created, reviewed, or endorsed the Gemma 4 implementation.

## What changed

The derivative removed the upstream architecture-specific runtime and its associated:

- model headers and C implementation;
- tokenizer and checkpoint-preparation path;
- fixtures, reference tools, and benchmarks;
- architecture documentation, diagrams, data, and included technical report.

It added a separate native implementation for the exact Gemma 4 26B-A4B Q4_0 GGUF
contract:

- bounded GGUF reader, strict configuration validation, and tensor binding;
- Gemma 4 tokenizer/chat formatting and incremental text inference;
- CPU AVX2 kernels, streamed routed experts, bounded CPU cache;
- NVIDIA OpenCL expert compute and a bounded VRAM cache;
- rolling chat context and authenticated localhost API;
- Gemma-specific tests, benchmarks, and documentation.

The repository history/project scaffolding and `third_party/json.h` remain derived from
the original distribution. Modified inherited files carry notices or are described in
`NOTICE` and this document.

## Apache-2.0 obligations

The source code is distributed under [Apache License 2.0](../LICENSE). In practical
terms, a public derivative should retain:

- a copy of the Apache-2.0 license;
- relevant copyright and attribution notices;
- a readable `NOTICE` containing retained upstream attribution;
- prominent notices identifying modified inherited files;
- third-party notices that still apply.

Apache-2.0 does not grant trademark permission beyond reasonable identification of the
work's origin. Do not present this derivative as an official release from the upstream
project or Google.

## Gemma 4 weights

No model weights are stored in this repository. The official Gemma 4 release and model
card identify Apache-2.0 as the model license. Users must still inspect and comply with
the license and notices shipped with the exact checkpoint they download or redistribute:

- [Official Gemma 4 Apache-2.0 license](https://ai.google.dev/gemma/apache_2)
- [Official Google Gemma 4 26B-A4B base model card](https://huggingface.co/google/gemma-4-26B-A4B)
- [Official Google instruction-tuned QAT Q4_0 GGUF](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)

Gemma is a trademark of Google. This project is not affiliated with or endorsed by
Google, Google DeepMind, Moonshot AI, Fareed Khan, or upstream contributors.

This document records project provenance and is not legal advice.
