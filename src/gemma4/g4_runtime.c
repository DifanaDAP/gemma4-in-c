/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include "g4_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double monotonic_seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static double profile_mark(const G4Runtime *r)
{
    return r->profile_enabled ? monotonic_seconds() : 0.0;
}

static void profile_add(const G4Runtime *r, double start, double *total)
{
    if (r->profile_enabled) *total += monotonic_seconds() - start;
}

static float *floats(size_t n) { return (float *)calloc(n, sizeof(float)); }

static int alloc_scratch(G4Runtime *r)
{
    const G4Config *c = &r->model.config;
    const uint32_t max_q = c->n_head * c->global_key_dim;
    const uint32_t max_kv = 8u * c->local_key_dim;
    const uint32_t max_ff = c->dense_ff;
    r->x = floats(c->dim); r->norm = floats(c->dim); r->tmp = floats(c->dim);
    r->q = floats(max_q); r->k = floats(max_kv); r->v = floats(max_kv);
    r->attn = floats(max_q); r->gate = floats(max_ff); r->up = floats(max_ff);
    r->hidden = floats(max_ff); r->dense_out = floats(c->dim);
    r->router_in = floats(c->dim); r->router_logits = floats(c->n_expert);
    r->expert_gate_up = floats(2u * c->expert_ff);
    r->expert_hidden = floats(c->expert_ff); r->expert_out = floats(c->dim);
    r->moe_out = floats(c->dim);
    r->scores = floats(r->global_context > c->sliding_window
                       ? r->global_context : c->sliding_window);
    const uint64_t gate_bytes = g4_expert_gate_up_bytes(&r->model.layer[0], c->n_expert);
    const uint64_t down_bytes = g4_expert_down_bytes(&r->model.layer[0], c->n_expert);
    if (gate_bytes > SIZE_MAX / c->n_expert_used || down_bytes > SIZE_MAX / c->n_expert_used)
        return -1;
    r->packed_gate_up = malloc((size_t)gate_bytes * c->n_expert_used);
    r->packed_down = malloc((size_t)down_bytes * c->n_expert_used);
    return r->x && r->norm && r->tmp && r->q && r->k && r->v && r->attn &&
           r->gate && r->up && r->hidden && r->dense_out && r->router_in &&
           r->router_logits && r->expert_gate_up && r->expert_hidden &&
           r->expert_out && r->moe_out && r->scores && r->packed_gate_up &&
           r->packed_down ? 0 : -1;
}

static int alloc_cache(G4Runtime *r)
{
    const G4Config *c = &r->model.config;
    for (uint32_t i = 0; i < c->n_layer; i++) {
        G4KVCache *kv = &r->cache[i];
        kv->capacity = c->is_local[i]
            ? (c->sliding_window < r->global_context ? c->sliding_window : r->global_context)
            : r->global_context;
        kv->n_kv_head = c->n_kv_head[i];
        kv->head_dim = c->is_local[i] ? c->local_key_dim : c->global_key_dim;
        const size_t width = (size_t)kv->n_kv_head * kv->head_dim;
        if (!kv->capacity || width > SIZE_MAX / kv->capacity) return -1;
        kv->k = floats(width * kv->capacity);
        kv->v = floats(width * kv->capacity);
        if (!kv->k || !kv->v) return -1;
    }
    return 0;
}

int g4_runtime_open_device(G4Runtime *r, const char *path, uint32_t global_context,
                           G4Device device)
{
    if (!r || !path || !global_context) return -1;
    memset(r, 0, sizeof *r);
    r->gguf.fd = -1;
    r->global_context = global_context;
    char err[192] = {0};
    if (g4_backend_resolve(device, &r->backend, err, sizeof err)) {
        fprintf(stderr, "g4_runtime: %s\n", err);
        g4_runtime_close(r);
        return -1;
    }
    if (g4_gguf_open(&r->gguf, path) ||
        g4_bind_26b(&r->gguf, &r->model, err, sizeof err)) {
        if (err[0]) fprintf(stderr, "g4_runtime: %s\n", err);
        g4_runtime_close(r);
        return -1;
    }
    if (global_context > r->model.config.context) {
        fputs("g4_runtime: requested context exceeds checkpoint limit\n", stderr);
        g4_runtime_close(r);
        return -1;
    }
    if (g4_store_init(&r->store, &r->gguf) ||
        g4_store_load_resident(&r->store, &r->model, 1) ||
        alloc_cache(r) || alloc_scratch(r)) {
        fputs("g4_runtime: could not allocate or load resident state\n", stderr);
        g4_runtime_close(r);
        return -1;
    }
    if (device == G4_DEVICE_AUTO || device == G4_DEVICE_CUDA) {
        const G4Config *c = &r->model.config;
        const size_t gate = (size_t)g4_expert_gate_up_bytes(&r->model.layer[0], c->n_expert);
        const size_t down = (size_t)g4_expert_down_bytes(&r->model.layer[0], c->n_expert);
        if (!g4_gpu_create(&r->gpu, c->dim, c->expert_ff, c->n_expert_used,
                           gate, down, err, sizeof err)) {
            r->backend.active = G4_DEVICE_CUDA;
            r->backend.name = "gpu-opencl";
        } else if (device == G4_DEVICE_CUDA) {
            fprintf(stderr, "g4_runtime: GPU requested but unavailable: %s\n", err);
            g4_runtime_close(r);
            return -1;
        }
    }
    return 0;
}

int g4_runtime_open(G4Runtime *r, const char *path, uint32_t global_context)
{
    return g4_runtime_open_device(r, path, global_context, G4_DEVICE_CPU);
}

void g4_runtime_close(G4Runtime *r)
{
    if (!r) return;
    for (uint32_t i = 0; i < G4_MAX_LAYERS; i++) {
        free(r->cache[i].k);
        free(r->cache[i].v);
    }
    free(r->x); free(r->norm); free(r->tmp); free(r->q); free(r->k); free(r->v);
    free(r->attn); free(r->gate); free(r->up); free(r->hidden); free(r->dense_out);
    free(r->router_in); free(r->router_logits); free(r->expert_gate_up);
    free(r->expert_hidden); free(r->expert_out); free(r->moe_out); free(r->scores);
    free(r->packed_gate_up); free(r->packed_down);
    g4_gpu_destroy(r->gpu);
    free(r->expert_cache.data);
    free(r->expert_cache.expert);
    free(r->expert_cache.stamp);
    g4_store_free(&r->store);
    g4_gguf_close(&r->gguf);
    memset(r, 0, sizeof *r);
    r->gguf.fd = -1;
}

void g4_runtime_enable_profile(G4Runtime *r, int enabled)
{
    if (r) r->profile_enabled = enabled != 0;
}

void g4_runtime_reset(G4Runtime *r)
{
    if (!r) return;
    r->position = 0;
    memset(&r->stats, 0, sizeof r->stats);
    for (uint32_t i = 0; i < r->model.config.n_layer; i++) r->cache[i].count = 0;
}

uint32_t g4_runtime_context_used(const G4Runtime *r)
{
    if (!r) return 0;
    uint32_t used = 0;
    for (uint32_t i = 0; i < r->model.config.n_layer; i++)
        if (r->cache[i].count > used) used = r->cache[i].count;
    return used;
}

int g4_runtime_trim_context(G4Runtime *r, uint32_t keep_tokens)
{
    if (!r || keep_tokens > r->global_context) return -1;
    const G4Config *c = &r->model.config;
    for (uint32_t i = 0; i < c->n_layer; i++) {
        G4KVCache *kv = &r->cache[i];
        if (kv->count <= keep_tokens) continue;
        if (!c->is_local[i] && keep_tokens) {
            const size_t width = (size_t)kv->n_kv_head * kv->head_dim;
            const size_t source = (size_t)(kv->count - keep_tokens) * width;
            const size_t values = (size_t)keep_tokens * width;
            memmove(kv->k, kv->k + source, values * sizeof(float));
            memmove(kv->v, kv->v + source, values * sizeof(float));
        }
        /* Local caches are circular. Reducing count is sufficient: the absolute
         * position still identifies the newest keep_tokens slots. */
        kv->count = keep_tokens;
    }
    return 0;
}

int g4_runtime_set_expert_cache_mb(G4Runtime *r, uint32_t megabytes)
{
    if (!r) return -1;
    G4ExpertCache *cache = &r->expert_cache;
    free(cache->data);
    free(cache->expert);
    free(cache->stamp);
    memset(cache, 0, sizeof *cache);
    if (r->gpu) {
        uint32_t unused_slots = 0; size_t unused_bytes = 0;
        char gpu_error[192] = {0};
        if (g4_gpu_cache_configure(r->gpu, 0, 0, &unused_slots, &unused_bytes,
                                   gpu_error, sizeof gpu_error)) return -1;
    }
    if (!megabytes) return 0;

    const G4Config *c = &r->model.config;
    const size_t gate = (size_t)g4_expert_gate_up_bytes(&r->model.layer[0], c->n_expert);
    const size_t down = (size_t)g4_expert_down_bytes(&r->model.layer[0], c->n_expert);
    if (!gate || !down || gate > SIZE_MAX - down) return -1;
    const size_t stride = gate + down;
    const uint64_t budget = (uint64_t)megabytes * 1024u * 1024u;
    const uint64_t per_layer = budget / stride / c->n_layer;
    if (!per_layer || per_layer > UINT32_MAX) return -1;
    const size_t slots = (size_t)per_layer * c->n_layer;
    if (slots > SIZE_MAX / stride || slots > SIZE_MAX / sizeof(uint32_t) ||
        slots > SIZE_MAX / sizeof(uint64_t)) return -1;

    if (r->gpu && per_layer >= c->n_expert_used) {
        char gpu_error[192] = {0};
        uint32_t gpu_slots = 0; size_t gpu_bytes = 0;
        if (g4_gpu_cache_configure(r->gpu, c->n_layer, budget, &gpu_slots,
                                   &gpu_bytes, gpu_error, sizeof gpu_error)) {
            fprintf(stderr, "g4_runtime: %s\n", gpu_error);
            return -1;
        }
        cache->expert = (uint32_t *)malloc((size_t)gpu_slots * c->n_layer * sizeof *cache->expert);
        cache->stamp = (uint64_t *)calloc((size_t)gpu_slots * c->n_layer, sizeof *cache->stamp);
        if (!cache->expert || !cache->stamp) {
            free(cache->expert); free(cache->stamp); memset(cache, 0, sizeof *cache); return -1;
        }
        const size_t gpu_total_slots = (size_t)gpu_slots * c->n_layer;
        for (size_t i = 0; i < gpu_total_slots; i++) cache->expert[i] = UINT32_MAX;
        cache->gate_bytes = gate; cache->down_bytes = down; cache->stride = stride;
        cache->bytes = gpu_bytes; cache->slots_per_layer = gpu_slots;
        cache->gpu_resident = 1;
        return 0;
    }

    cache->data = (unsigned char *)malloc(slots * stride);
    cache->expert = (uint32_t *)malloc(slots * sizeof *cache->expert);
    cache->stamp = (uint64_t *)calloc(slots, sizeof *cache->stamp);
    if (!cache->data || !cache->expert || !cache->stamp) {
        free(cache->data); free(cache->expert); free(cache->stamp);
        memset(cache, 0, sizeof *cache);
        return -1;
    }
    for (size_t i = 0; i < slots; i++) cache->expert[i] = UINT32_MAX;
    cache->gate_bytes = gate;
    cache->down_bytes = down;
    cache->stride = stride;
    cache->bytes = slots * stride;
    cache->slots_per_layer = (uint32_t)per_layer;
    return 0;
}

static const void *weight(const G4Runtime *r, const G4GgufTensor *t)
{
    return g4_store_get(&r->store, t);
}

static size_t expert_cache_find(const G4ExpertCache *cache, uint32_t layer,
                                uint32_t expert)
{
    const size_t first = (size_t)layer * cache->slots_per_layer;
    for (uint32_t i = 0; i < cache->slots_per_layer; i++)
        if (cache->expert[first + i] == expert) return first + i;
    return SIZE_MAX;
}

static size_t expert_cache_victim(const G4ExpertCache *cache, uint32_t layer)
{
    const size_t first = (size_t)layer * cache->slots_per_layer;
    size_t victim = first;
    for (uint32_t i = 0; i < cache->slots_per_layer; i++) {
        const size_t slot = first + i;
        if (cache->expert[slot] == UINT32_MAX) return slot;
        if (cache->stamp[slot] < cache->stamp[victim]) victim = slot;
    }
    return victim;
}

static int read_experts(G4Runtime *r, uint32_t layer_index,
                        const G4LayerIndex *layer, const uint32_t *selected,
                        uint32_t k)
{
    const G4Config *c = &r->model.config;
    const size_t gate_bytes = (size_t)g4_expert_gate_up_bytes(layer, c->n_expert);
    const size_t down_bytes = (size_t)g4_expert_down_bytes(layer, c->n_expert);
    G4ExpertCache *cache = &r->expert_cache;
    if (!cache->slots_per_layer) {
        if (g4_read_expert_batch(&r->gguf, layer, c->n_expert, selected, k,
                                 r->packed_gate_up, r->packed_down)) return -1;
        r->stats.expert_cache_misses += k;
        r->stats.expert_bytes_read += (gate_bytes + down_bytes) * k;
        return 0;
    }
    if (gate_bytes != cache->gate_bytes || down_bytes != cache->down_bytes) return -1;

    uint32_t misses[8], destinations[8];
    size_t hit_slots[8];
    uint32_t miss_count = 0;
    for (uint32_t i = 0; i < k; i++) {
        const size_t slot = expert_cache_find(cache, layer_index, selected[i]);
        hit_slots[i] = slot;
        if (slot == SIZE_MAX) {
            misses[miss_count] = selected[i];
            destinations[miss_count++] = i;
            r->stats.expert_cache_misses++;
        } else {
            cache->stamp[slot] = ++cache->clock;
            r->stats.expert_cache_hits++;
        }
    }
    if (miss_count &&
        g4_read_expert_batch(&r->gguf, layer, c->n_expert, misses, miss_count,
                             r->packed_gate_up, r->packed_down)) return -1;
    r->stats.expert_bytes_read += (gate_bytes + down_bytes) * miss_count;

    /* Compact reads occupy slots 0..miss_count. Scatter backwards so source
     * bytes cannot be overwritten before they are moved. */
    for (uint32_t n = miss_count; n-- > 0;) {
        const uint32_t destination = destinations[n];
        memmove((unsigned char *)r->packed_gate_up + destination * gate_bytes,
                (unsigned char *)r->packed_gate_up + n * gate_bytes, gate_bytes);
        memmove((unsigned char *)r->packed_down + destination * down_bytes,
                (unsigned char *)r->packed_down + n * down_bytes, down_bytes);
    }
    for (uint32_t i = 0; i < k && !cache->gpu_resident; i++) {
        if (hit_slots[i] == SIZE_MAX) continue;
        const unsigned char *entry = cache->data + hit_slots[i] * cache->stride;
        memcpy((unsigned char *)r->packed_gate_up + i * gate_bytes, entry, gate_bytes);
        memcpy((unsigned char *)r->packed_down + i * down_bytes,
               entry + gate_bytes, down_bytes);
    }
    /* Retain the highest-ranked routed experts. Rewriting hits as well as misses
     * prevents a lower-ranked miss from evicting a higher-ranked hit. */
    const uint32_t retain = cache->slots_per_layer < k ? cache->slots_per_layer : k;
    for (uint32_t rank = 0; rank < retain; rank++) {
        size_t slot = expert_cache_find(cache, layer_index, selected[rank]);
        const int is_miss = slot == SIZE_MAX;
        if (is_miss) slot = expert_cache_victim(cache, layer_index);
        if (cache->gpu_resident) {
            if (is_miss) {
                char gpu_error[192] = {0};
                if (g4_gpu_cache_store(r->gpu, layer_index,
                                       (uint32_t)(slot - (size_t)layer_index * cache->slots_per_layer),
                                       (unsigned char *)r->packed_gate_up + rank * gate_bytes,
                                       (unsigned char *)r->packed_down + rank * down_bytes,
                                       gpu_error, sizeof gpu_error)) {
                    fprintf(stderr, "g4_runtime: %s\n", gpu_error);
                    return -1;
                }
            }
        } else {
            unsigned char *entry = cache->data + slot * cache->stride;
            memcpy(entry, (unsigned char *)r->packed_gate_up + rank * gate_bytes,
                   gate_bytes);
            memcpy(entry + gate_bytes,
                   (unsigned char *)r->packed_down + rank * down_bytes, down_bytes);
        }
        cache->expert[slot] = selected[rank];
        cache->stamp[slot] = ++cache->clock;
    }
    return 0;
}

static void normalize_heads(float *x, uint32_t n_head, uint32_t head_dim,
                            const float *scale, float eps)
{
    for (uint32_t h = 0; h < n_head; h++)
        g4_rmsnorm(x + (size_t)h * head_dim, x + (size_t)h * head_dim,
                   scale, head_dim, eps);
}

static int attention(G4Runtime *r, uint32_t layer_index, uint64_t position,
                     uint32_t q_width, uint32_t kv_width)
{
    const G4Config *c = &r->model.config;
    G4KVCache *cache = &r->cache[layer_index];
    const uint32_t slot = c->is_local[layer_index]
        ? (uint32_t)(position % cache->capacity) : cache->count;
    if (slot >= cache->capacity) {
        fputs("g4_runtime: global KV context exhausted\n", stderr);
        return -1;
    }
    memcpy(cache->k + (size_t)slot * kv_width, r->k, kv_width * sizeof(float));
    memcpy(cache->v + (size_t)slot * kv_width, r->v, kv_width * sizeof(float));
    if (cache->count < cache->capacity) cache->count++;

    const uint32_t group = c->n_head / cache->n_kv_head;
    for (uint32_t qh = 0; qh < c->n_head; qh++) {
        const uint32_t kh = qh / group;
        const float *query = r->q + (size_t)qh * cache->head_dim;
        float max_score = -INFINITY;
        for (uint32_t j = 0; j < cache->count; j++) {
            const uint32_t at = c->is_local[layer_index]
                ? (uint32_t)((position + cache->capacity + 1 - cache->count + j) % cache->capacity)
                : j;
            const float *key = cache->k + (size_t)at * kv_width + (size_t)kh * cache->head_dim;
            double dot = 0.0;
            for (uint32_t d = 0; d < cache->head_dim; d++) dot += (double)query[d] * key[d];
            r->scores[j] = (float)dot;
            if (r->scores[j] > max_score) max_score = r->scores[j];
        }
        double sum = 0.0;
        for (uint32_t j = 0; j < cache->count; j++) {
            r->scores[j] = expf(r->scores[j] - max_score);
            sum += r->scores[j];
        }
        const float inv = (float)(1.0 / sum);
        float *out = r->attn + (size_t)qh * cache->head_dim;
        memset(out, 0, cache->head_dim * sizeof(float));
        for (uint32_t j = 0; j < cache->count; j++) {
            const uint32_t at = c->is_local[layer_index]
                ? (uint32_t)((position + cache->capacity + 1 - cache->count + j) % cache->capacity)
                : j;
            const float *value = cache->v + (size_t)at * kv_width + (size_t)kh * cache->head_dim;
            const float p = r->scores[j] * inv;
            for (uint32_t d = 0; d < cache->head_dim; d++) out[d] += p * value[d];
        }
    }
    (void)q_width;
    return 0;
}

static int layer_step(G4Runtime *r, uint32_t i)
{
    const G4Config *c = &r->model.config;
    const G4LayerIndex *l = &r->model.layer[i];
    const uint32_t head_dim = c->is_local[i] ? c->local_key_dim : c->global_key_dim;
    const uint32_t q_width = c->n_head * head_dim;
    const uint32_t kv_width = c->n_kv_head[i] * head_dim;
    const float eps = c->rms_epsilon;

    double phase = profile_mark(r);
    g4_rmsnorm(r->norm, r->x, weight(r, l->attn_norm), c->dim, eps);
    g4_matvec_q4_0(r->q, r->norm, weight(r, l->attn_q), c->dim, q_width);
    g4_matvec_q4_0(r->k, r->norm, weight(r, l->attn_k), c->dim, kv_width);
    if (l->attn_v) g4_matvec_q4_0(r->v, r->norm, weight(r, l->attn_v), c->dim, kv_width);
    else memcpy(r->v, r->k, kv_width * sizeof(float));
    normalize_heads(r->q, c->n_head, head_dim, weight(r, l->attn_q_norm), eps);
    normalize_heads(r->k, c->n_kv_head[i], head_dim, weight(r, l->attn_k_norm), eps);
    normalize_heads(r->v, c->n_kv_head[i], head_dim, NULL, eps);
    const int rotated = c->is_local[i] ? (int)head_dim : (int)head_dim / 4;
    const float base = c->is_local[i] ? c->local_rope_base : c->global_rope_base;
    for (uint32_t h = 0; h < c->n_head; h++)
        if (g4_rope(r->q + (size_t)h * head_dim, head_dim, rotated, r->position, base)) return -1;
    for (uint32_t h = 0; h < c->n_kv_head[i]; h++)
        if (g4_rope(r->k + (size_t)h * head_dim, head_dim, rotated, r->position, base)) return -1;
    if (attention(r, i, r->position, q_width, kv_width)) return -1;
    g4_matvec_q4_0(r->tmp, r->attn, weight(r, l->attn_out), q_width, c->dim);
    g4_rmsnorm(r->tmp, r->tmp, weight(r, l->post_attn_norm), c->dim, eps);
    for (uint32_t d = 0; d < c->dim; d++) r->tmp[d] += r->x[d]; /* attn_out */
    profile_add(r, phase, &r->stats.attention_seconds);

    phase = profile_mark(r);
    g4_rmsnorm(r->norm, r->tmp, weight(r, l->dense_norm), c->dim, eps);
    g4_matvec_q4_0(r->gate, r->norm, weight(r, l->dense_gate), c->dim, c->dense_ff);
    g4_matvec_q4_0(r->up, r->norm, weight(r, l->dense_up), c->dim, c->dense_ff);
    for (uint32_t d = 0; d < c->dense_ff; d++) r->hidden[d] = g4_gelu(r->gate[d]) * r->up[d];
    g4_matvec_q4_0(r->dense_out, r->hidden, weight(r, l->dense_down), c->dense_ff, c->dim);
    g4_rmsnorm(r->dense_out, r->dense_out, weight(r, l->dense_post_norm), c->dim, eps);
    profile_add(r, phase, &r->stats.dense_seconds);

    phase = profile_mark(r);
    g4_rmsnorm(r->norm, r->tmp, weight(r, l->moe_norm), c->dim, eps);
    g4_rmsnorm(r->router_in, r->tmp, NULL, c->dim, eps);
    const float root_dim = 1.0f / sqrtf((float)c->dim);
    const float *router_scale = (const float *)weight(r, l->router_scale);
    for (uint32_t d = 0; d < c->dim; d++) r->router_in[d] *= root_dim * router_scale[d];
    g4_matvec_f32(r->router_logits, r->router_in, weight(r, l->router_weight),
                  c->dim, c->n_expert);
    uint32_t selected[8];
    float routing[8];
    if (g4_topk_softmax(selected, routing, r->router_logits,
                        c->n_expert, c->n_expert_used)) return -1;
    profile_add(r, phase, &r->stats.routing_seconds);

    phase = profile_mark(r);
    if (read_experts(r, i, l, selected, c->n_expert_used)) return -1;
    profile_add(r, phase, &r->stats.expert_io_seconds);

    phase = profile_mark(r);
    const uint64_t gate_bytes = g4_expert_gate_up_bytes(l, c->n_expert);
    const uint64_t down_bytes = g4_expert_down_bytes(l, c->n_expert);
    const float *expert_scale = (const float *)weight(r, l->expert_down_scale);
    if (r->gpu) {
        float mix[8];
        uint32_t gpu_slots[8];
        char gpu_error[192] = {0};
        for (uint32_t e = 0; e < c->n_expert_used; e++)
            mix[e] = routing[e] * expert_scale[selected[e]];
        int gpu_status;
        if (r->expert_cache.gpu_resident) {
            for (uint32_t e = 0; e < c->n_expert_used; e++) {
                const size_t slot = expert_cache_find(&r->expert_cache, i, selected[e]);
                if (slot == SIZE_MAX) return -1;
                gpu_slots[e] = (uint32_t)(slot - (size_t)i * r->expert_cache.slots_per_layer);
            }
            gpu_status = g4_gpu_run_cached_experts(r->gpu, i, gpu_slots,
                                                   r->moe_out, r->norm, mix,
                                                   gpu_error, sizeof gpu_error);
        } else {
            gpu_status = g4_gpu_run_experts(r->gpu, r->moe_out, r->norm,
                                            r->packed_gate_up, r->packed_down, mix,
                                            gpu_error, sizeof gpu_error);
        }
        if (gpu_status) {
            fprintf(stderr, "g4_runtime: %s\n", gpu_error);
            return -1;
        }
    } else {
        memset(r->moe_out, 0, c->dim * sizeof(float));
        for (uint32_t e = 0; e < c->n_expert_used; e++) {
            const void *gate_w = (const unsigned char *)r->packed_gate_up + e * gate_bytes;
            const void *down_w = (const unsigned char *)r->packed_down + e * down_bytes;
            g4_matvec_q4_0(r->expert_gate_up, r->norm, gate_w, c->dim, 2u * c->expert_ff);
            for (uint32_t d = 0; d < c->expert_ff; d++)
                r->expert_hidden[d] = g4_gelu(r->expert_gate_up[d]) *
                                      r->expert_gate_up[d + c->expert_ff];
            g4_matvec_q4_0(r->expert_out, r->expert_hidden, down_w, c->expert_ff, c->dim);
            const float mix = routing[e] * expert_scale[selected[e]];
            for (uint32_t d = 0; d < c->dim; d++) r->moe_out[d] += mix * r->expert_out[d];
        }
    }
    g4_rmsnorm(r->moe_out, r->moe_out, weight(r, l->moe_post_norm), c->dim, eps);
    for (uint32_t d = 0; d < c->dim; d++) r->norm[d] = r->dense_out[d] + r->moe_out[d];
    g4_rmsnorm(r->norm, r->norm, weight(r, l->ffw_post_norm), c->dim, eps);
    const float layer_scale = *(const float *)weight(r, l->layer_scale);
    for (uint32_t d = 0; d < c->dim; d++) r->x[d] = (r->tmp[d] + r->norm[d]) * layer_scale;
    profile_add(r, phase, &r->stats.expert_compute_seconds);
    return 0;
}

static int runtime_forward(G4Runtime *r, uint32_t token, float *logits)
{
    if (!r || token >= r->model.config.vocab_size) return -1;
    const G4Config *c = &r->model.config;
    double phase = profile_mark(r);
    const unsigned char *embedding = (const unsigned char *)weight(r, r->model.token_embedding);
    const uint64_t row_bytes = r->model.token_embedding->nbytes / c->vocab_size;
    g4_dequant_row_q6_k(r->x, embedding + token * row_bytes, c->dim);
    const float embed_scale = sqrtf((float)c->dim);
    for (uint32_t d = 0; d < c->dim; d++) r->x[d] *= embed_scale;
    profile_add(r, phase, &r->stats.embedding_seconds);
    for (uint32_t i = 0; i < c->n_layer; i++) if (layer_step(r, i)) return -1;
    if (logits) {
        phase = profile_mark(r);
        g4_rmsnorm(r->x, r->x, weight(r, r->model.output_norm), c->dim, c->rms_epsilon);
        g4_matvec_q6_k(logits, r->x, embedding, c->dim, c->vocab_size);
        g4_softcap(logits, c->vocab_size, c->final_logit_softcap);
        profile_add(r, phase, &r->stats.logits_seconds);
    }
    if (r->profile_enabled) r->stats.steps++;
    r->position++;
    return 0;
}

int g4_runtime_step(G4Runtime *r, uint32_t token, float *logits)
{
    return logits ? runtime_forward(r, token, logits) : -1;
}

int g4_runtime_consume(G4Runtime *r, uint32_t token)
{
    return runtime_forward(r, token, NULL);
}
