/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200112L

#include "g4_store.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int g4_store_init(G4Store *s, const G4Gguf *g)
{
    if (!s || !g) return -1;
    memset(s, 0, sizeof *s);
    s->data = (void **)calloc(g->n_tensor, sizeof *s->data);
    if (g->n_tensor && !s->data) return -1;
    s->gguf = g;
    return 0;
}

void g4_store_free(G4Store *s)
{
    if (!s) return;
    if (s->data && s->gguf)
        for (size_t i = 0; i < s->gguf->n_tensor; i++) free(s->data[i]);
    free(s->data);
    memset(s, 0, sizeof *s);
}

static int tensor_index(const G4Store *s, const G4GgufTensor *t, size_t *index)
{
    if (!s || !s->gguf || !t || t < s->gguf->tensor ||
        t >= s->gguf->tensor + s->gguf->n_tensor) return -1;
    *index = (size_t)(t - s->gguf->tensor);
    return 0;
}

int g4_store_load(G4Store *s, const G4GgufTensor *t)
{
    size_t i;
    if (tensor_index(s, t, &i) || t->nbytes > SIZE_MAX) return -1;
    if (s->data[i]) return 0;
    void *p = NULL;
    if (posix_memalign(&p, 64, (size_t)t->nbytes)) return -1;
    if (g4_gguf_read(s->gguf, t, 0, p, (size_t)t->nbytes) != (int64_t)t->nbytes) {
        free(p);
        return -1;
    }
    s->data[i] = p;
    s->bytes += t->nbytes;
    return 0;
}

void *g4_store_get(const G4Store *s, const G4GgufTensor *t)
{
    size_t i;
    return tensor_index(s, t, &i) ? NULL : s->data[i];
}

int g4_store_load_resident(G4Store *s, const G4ModelIndex *m, int include_embedding)
{
    if (!s || !m || !s->gguf) return -1;
    for (size_t i = 0; i < s->gguf->n_tensor; i++) {
        const G4GgufTensor *t = &s->gguf->tensor[i];
        const int expert = strstr(t->name, "ffn_gate_up_exps.weight") != NULL ||
                           strstr(t->name, "ffn_down_exps.weight") != NULL;
        if (expert || (!include_embedding && t == m->token_embedding)) continue;
        if (g4_store_load(s, t)) {
            fprintf(stderr, "g4_store: failed to load resident tensor %s\n", t->name);
            return -1;
        }
    }
    return 0;
}

uint64_t g4_expert_gate_up_bytes(const G4LayerIndex *l, uint32_t n_expert)
{
    return l && l->expert_gate_up && n_expert &&
           l->expert_gate_up->nbytes % n_expert == 0
        ? l->expert_gate_up->nbytes / n_expert : 0;
}

uint64_t g4_expert_down_bytes(const G4LayerIndex *l, uint32_t n_expert)
{
    return l && l->expert_down && n_expert && l->expert_down->nbytes % n_expert == 0
        ? l->expert_down->nbytes / n_expert : 0;
}

int g4_read_expert_batch(const G4Gguf *g, const G4LayerIndex *l,
                         uint32_t n_expert, const uint32_t *experts, uint32_t k,
                         void *gate_buffer, void *down_buffer)
{
    const uint64_t gate_bytes = g4_expert_gate_up_bytes(l, n_expert);
    const uint64_t down_bytes = g4_expert_down_bytes(l, n_expert);
    if (!g || !l || !experts || !k || !gate_buffer || !down_buffer ||
        !gate_bytes || !down_bytes || gate_bytes > SIZE_MAX || down_bytes > SIZE_MAX)
        return -1;
    int failed = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:failed) if (k > 1)
#endif
    for (uint32_t i = 0; i < k; i++) {
        if (experts[i] >= n_expert ||
            g4_gguf_read(g, l->expert_gate_up, experts[i] * gate_bytes,
                         (unsigned char *)gate_buffer + i * gate_bytes,
                         (size_t)gate_bytes) != (int64_t)gate_bytes ||
            g4_gguf_read(g, l->expert_down, experts[i] * down_bytes,
                         (unsigned char *)down_buffer + i * down_bytes,
                         (size_t)down_bytes) != (int64_t)down_bytes)
            failed++;
    }
    return failed ? -1 : 0;
}
