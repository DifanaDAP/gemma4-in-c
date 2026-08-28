/* SPDX-License-Identifier: Apache-2.0 */
#include "g4_bind.h"

#include <stdio.h>
#include <string.h>

static int fail(char *err, size_t n, const char *message)
{
    if (err && n) snprintf(err, n, "%s", message);
    return -1;
}

static const G4GgufTensor *expect(const G4Gguf *g, const char *name,
                                  uint32_t type, uint32_t n_dims,
                                  uint64_t d0, uint64_t d1, uint64_t d2,
                                  char *err, size_t err_size)
{
    const G4GgufTensor *t = g4_gguf_find_tensor(g, name);
    const uint64_t dims[3] = {d0, d1, d2};
    if (t && t->type == type && t->n_dims == n_dims) {
        uint32_t i;
        for (i = 0; i < n_dims; i++) if (t->dim[i] != dims[i]) break;
        if (i == n_dims) return t;
    }
    if (err && err_size)
        snprintf(err, err_size, "missing or incompatible tensor: %s", name);
    return NULL;
}

static const G4GgufTensor *layer_tensor(const G4Gguf *g, uint32_t layer,
                                        const char *suffix, uint32_t type,
                                        uint32_t n_dims, uint64_t d0,
                                        uint64_t d1, uint64_t d2,
                                        char *err, size_t err_size)
{
    char name[128];
    snprintf(name, sizeof name, "blk.%u.%s", layer, suffix);
    return expect(g, name, type, n_dims, d0, d1, d2, err, err_size);
}

#define BIND(field, suffix, type, nd, d0, d1, d2) \
    do { \
        l->field = layer_tensor(g, i, suffix, type, nd, d0, d1, d2, err, err_size); \
        if (!l->field) return -1; \
    } while (0)

int g4_bind_26b(const G4Gguf *g, G4ModelIndex *m, char *err, size_t err_size)
{
    if (!g || !m) return fail(err, err_size, "null GGUF or model index");
    memset(m, 0, sizeof *m);
    if (g4_config_load_26b(g, &m->config, err, err_size)) return -1;
    const G4Config *c = &m->config;
    m->output_norm = expect(g, "output_norm.weight", G4_GGML_F32, 1,
                            c->dim, 0, 0, err, err_size);
    m->token_embedding = expect(g, "token_embd.weight", G4_GGML_Q6_K, 2,
                                c->dim, c->vocab_size, 0, err, err_size);
    m->rope_freqs = expect(g, "rope_freqs.weight", G4_GGML_F32, 1,
                           c->global_key_dim / 2, 0, 0, err, err_size);
    if (!m->output_norm || !m->token_embedding || !m->rope_freqs) return -1;

    for (uint32_t i = 0; i < c->n_layer; i++) {
        G4LayerIndex *l = &m->layer[i];
        const uint32_t head_dim = c->is_local[i] ? c->local_key_dim : c->global_key_dim;
        const uint32_t kv_width = c->n_kv_head[i] * head_dim;
        const uint32_t q_width = c->n_head * head_dim;
        BIND(attn_norm, "attn_norm.weight", G4_GGML_F32, 1, c->dim, 0, 0);
        BIND(attn_q, "attn_q.weight", G4_GGML_Q4_0, 2, c->dim, q_width, 0);
        BIND(attn_k, "attn_k.weight", G4_GGML_Q4_0, 2, c->dim, kv_width, 0);
        if (c->is_local[i]) {
            BIND(attn_v, "attn_v.weight", G4_GGML_Q4_0, 2, c->dim, kv_width, 0);
        } else {
            char name[128];
            snprintf(name, sizeof name, "blk.%u.attn_v.weight", i);
            if (g4_gguf_find_tensor(g, name))
                return fail(err, err_size, "global attention must reuse K as V");
        }
        BIND(attn_q_norm, "attn_q_norm.weight", G4_GGML_F32, 1, head_dim, 0, 0);
        BIND(attn_k_norm, "attn_k_norm.weight", G4_GGML_F32, 1, head_dim, 0, 0);
        BIND(attn_out, "attn_output.weight", G4_GGML_Q4_0, 2, q_width, c->dim, 0);
        BIND(post_attn_norm, "post_attention_norm.weight", G4_GGML_F32, 1, c->dim, 0, 0);

        BIND(dense_norm, "ffn_norm.weight", G4_GGML_F32, 1, c->dim, 0, 0);
        BIND(dense_gate, "ffn_gate.weight", G4_GGML_Q4_0, 2, c->dim, c->dense_ff, 0);
        BIND(dense_up, "ffn_up.weight", G4_GGML_Q4_0, 2, c->dim, c->dense_ff, 0);
        BIND(dense_down, "ffn_down.weight", G4_GGML_Q4_0, 2, c->dense_ff, c->dim, 0);
        BIND(dense_post_norm, "post_ffw_norm_1.weight", G4_GGML_F32, 1, c->dim, 0, 0);

        BIND(moe_norm, "pre_ffw_norm_2.weight", G4_GGML_F32, 1, c->dim, 0, 0);
        BIND(router_scale, "ffn_gate_inp.scale", G4_GGML_F32, 1, c->dim, 0, 0);
        BIND(router_weight, "ffn_gate_inp.weight", G4_GGML_F32, 2, c->dim, c->n_expert, 0);
        BIND(expert_gate_up, "ffn_gate_up_exps.weight", G4_GGML_Q4_0, 3,
             c->dim, 2u * c->expert_ff, c->n_expert);
        BIND(expert_down, "ffn_down_exps.weight", G4_GGML_Q4_0, 3,
             c->expert_ff, c->dim, c->n_expert);
        BIND(expert_down_scale, "ffn_down_exps.scale", G4_GGML_F32, 1,
             c->n_expert, 0, 0);
        BIND(moe_post_norm, "post_ffw_norm_2.weight", G4_GGML_F32, 1, c->dim, 0, 0);
        BIND(ffw_post_norm, "post_ffw_norm.weight", G4_GGML_F32, 1, c->dim, 0, 0);
        BIND(layer_scale, "layer_output_scale.weight", G4_GGML_F32, 1, 1, 0, 0);

        m->expert_file_bytes += l->expert_gate_up->nbytes + l->expert_down->nbytes;
        m->active_expert_io += c->n_expert_used *
            (l->expert_gate_up->nbytes / c->n_expert +
             l->expert_down->nbytes / c->n_expert);
    }
    m->embedding_bytes = m->token_embedding->nbytes;
    for (size_t i = 0; i < g->n_tensor; i++) {
        const G4GgufTensor *t = &g->tensor[i];
        int expert = strstr(t->name, "ffn_gate_up_exps.weight") != NULL ||
                     strstr(t->name, "ffn_down_exps.weight") != NULL;
        if (t != m->token_embedding && !expert) m->resident_bytes += t->nbytes;
    }
    if (err && err_size) err[0] = '\0';
    return 0;
}

#undef BIND
