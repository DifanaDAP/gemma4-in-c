/* SPDX-License-Identifier: Apache-2.0 */
#ifndef G4_RUNTIME_H
#define G4_RUNTIME_H

#include "g4_backend.h"
#include "g4_gpu.h"
#include "g4_ops.h"
#include "g4_store.h"

#define G4_EXPERT_CACHE_AUTO UINT32_MAX

typedef struct {
    float *k, *v;
    uint32_t capacity, count, n_kv_head, head_dim;
} G4KVCache;

typedef struct {
    double embedding_seconds;
    double attention_seconds;
    double dense_seconds;
    double routing_seconds;
    double expert_io_seconds;
    double expert_compute_seconds;
    double logits_seconds;
    uint64_t expert_bytes_read;
    uint64_t expert_cache_hits;
    uint64_t expert_cache_misses;
    uint64_t steps;
} G4RuntimeStats;

typedef struct {
    unsigned char *data;
    uint32_t *expert;
    uint64_t *stamp;
    uint64_t clock;
    size_t gate_bytes, down_bytes, stride, bytes;
    uint32_t slots_per_layer;
    int gpu_resident;
} G4ExpertCache;

typedef struct {
    G4Gguf gguf;
    G4Backend backend;
    G4Gpu *gpu;
    G4ModelIndex model;
    G4Store store;
    G4ExpertCache expert_cache;
    G4KVCache cache[G4_MAX_LAYERS];
    uint64_t position;
    uint32_t global_context;

    /* Reused token scratch; no allocation occurs inside g4_runtime_step. */
    float *x, *norm, *tmp, *q, *k, *v, *attn;
    float *gate, *up, *hidden, *dense_out;
    float *router_in, *router_logits, *expert_gate_up, *expert_hidden;
    float *expert_out, *moe_out, *scores;
    void *packed_gate_up, *packed_down;
    int profile_enabled;
    G4RuntimeStats stats;
} G4Runtime;

/* Opens, binds, and loads 1.469 GiB of resident weights. global_context controls the
 * five global KV caches and caps the 1024-token local rings for short runs. */
int  g4_runtime_open(G4Runtime *rt, const char *model_path,
                     uint32_t global_context);
int  g4_runtime_open_device(G4Runtime *rt, const char *model_path,
                            uint32_t global_context, G4Device device);
void g4_runtime_close(G4Runtime *rt);
void g4_runtime_enable_profile(G4Runtime *rt, int enabled);
/* Clear sequence/KV state while retaining resident weights and the expert cache. */
void g4_runtime_reset(G4Runtime *rt);
/* Number of tokens currently retained by the largest KV cache. */
uint32_t g4_runtime_context_used(const G4Runtime *rt);
/* Keep only the newest KV entries without replaying them. Absolute RoPE position is
 * preserved; this turns a full interactive context into a rolling window. */
int g4_runtime_trim_context(G4Runtime *rt, uint32_t keep_tokens);
/* A bounded per-layer LRU. Returns -1 if the budget cannot hold at least one
 * expert for every layer. Passing zero disables the cache. */
int  g4_runtime_set_expert_cache_mb(G4Runtime *rt, uint32_t megabytes);

/* Consume one token and produce next-token logits. logits must hold vocab_size floats.
 * This is incremental causal decoding; call repeatedly without resetting rt. */
int g4_runtime_step(G4Runtime *rt, uint32_t token, float *logits);
/* Consume a prompt/control token without the expensive vocabulary projection. */
int g4_runtime_consume(G4Runtime *rt, uint32_t token);

#endif /* G4_RUNTIME_H */
