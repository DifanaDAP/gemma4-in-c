/* SPDX-License-Identifier: Apache-2.0 */
#include "g4_config.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int fail(char *err, size_t n, const char *message)
{
    if (err && n) snprintf(err, n, "%s", message);
    return -1;
}

static int need_u32(const G4Gguf *g, const char *key, uint32_t *out,
                    char *err, size_t n)
{
    if (!g4_gguf_get_u32(g, key, out)) return 0;
    char message[192];
    snprintf(message, sizeof message, "missing or invalid u32 metadata: %s", key);
    return fail(err, n, message);
}

static int need_f32(const G4Gguf *g, const char *key, float *out,
                    char *err, size_t n)
{
    if (!g4_gguf_get_f32(g, key, out)) return 0;
    char message[192];
    snprintf(message, sizeof message, "missing or invalid f32 metadata: %s", key);
    return fail(err, n, message);
}

static int closef_(float a, float b)
{
    return fabsf(a - b) <= 1e-5f * fmaxf(1.0f, fabsf(b));
}

int g4_config_validate_26b(const G4Config *c, char *err, size_t n)
{
    if (!c) return fail(err, n, "null Gemma 4 config");
    if (c->n_layer != 30) return fail(err, n, "26B-A4B requires 30 layers");
    if (c->context != 262144 || c->dim != 2816 || c->dense_ff != 2112)
        return fail(err, n, "unexpected 26B-A4B context or dense dimensions");
    if (c->n_head != 16 || c->n_expert != 128 || c->n_expert_used != 8 ||
        c->expert_ff != 704)
        return fail(err, n, "unexpected 26B-A4B attention or expert dimensions");
    if (c->global_key_dim != 512 || c->global_value_dim != 512 ||
        c->local_key_dim != 256 || c->local_value_dim != 256 ||
        c->sliding_window != 1024)
        return fail(err, n, "unexpected global or sliding-attention dimensions");
    if (c->global_rope_dim != 512 || c->local_rope_dim != 256 ||
        c->shared_kv_layers != 0 || c->per_layer_input != 0)
        return fail(err, n, "unsupported RoPE, shared-KV, or per-layer input layout");
    if (c->vocab_size != 262144 || c->bos_id != 2 || c->eos_id != 1 ||
        c->unk_id != 3 || c->pad_id != 0 || c->mask_id != 4)
        return fail(err, n, "unexpected tokenizer vocabulary or special token ids");
    if (!closef_(c->global_rope_base, 1000000.0f) ||
        !closef_(c->local_rope_base, 10000.0f) ||
        !closef_(c->rms_epsilon, 1e-6f) ||
        !closef_(c->final_logit_softcap, 30.0f))
        return fail(err, n, "unexpected RoPE, RMSNorm, or logit-softcap constants");
    if (c->add_space_prefix || !c->add_bos)
        return fail(err, n, "unexpected tokenizer prefix or BOS policy");
    for (uint32_t i = 0; i < c->n_layer; i++) {
        const int want_local = i % 6 != 5;
        const uint32_t want_kv = want_local ? 8u : 2u;
        if (c->is_local[i] != want_local)
            return fail(err, n, "attention pattern must be five local layers then one global layer");
        if (c->n_kv_head[i] != want_kv)
            return fail(err, n, "KV head count does not match local/global attention");
    }
    if (c->is_local[c->n_layer - 1])
        return fail(err, n, "final Gemma 4 layer must use global attention");
    if (err && n) err[0] = '\0';
    return 0;
}

int g4_config_load_26b(const G4Gguf *g, G4Config *c,
                       char *err, size_t n)
{
    if (!g || !c) return fail(err, n, "null GGUF or Gemma 4 config");
    memset(c, 0, sizeof *c);
    const char *arch = NULL;
    if (g4_gguf_get_string(g, "general.architecture", &arch) || strcmp(arch, "gemma4"))
        return fail(err, n, "checkpoint architecture is not gemma4");

#define NEED_U32(key, field) \
    do { if (need_u32(g, key, &c->field, err, n)) return -1; } while (0)
#define NEED_F32(key, field) \
    do { if (need_f32(g, key, &c->field, err, n)) return -1; } while (0)
    NEED_U32("gemma4.block_count", n_layer);
    NEED_U32("gemma4.context_length", context);
    NEED_U32("gemma4.embedding_length", dim);
    NEED_U32("gemma4.feed_forward_length", dense_ff);
    NEED_U32("gemma4.attention.head_count", n_head);
    NEED_U32("gemma4.expert_count", n_expert);
    NEED_U32("gemma4.expert_used_count", n_expert_used);
    NEED_U32("gemma4.expert_feed_forward_length", expert_ff);
    NEED_U32("gemma4.attention.key_length", global_key_dim);
    NEED_U32("gemma4.attention.value_length", global_value_dim);
    NEED_U32("gemma4.attention.key_length_swa", local_key_dim);
    NEED_U32("gemma4.attention.value_length_swa", local_value_dim);
    NEED_U32("gemma4.attention.sliding_window", sliding_window);
    NEED_U32("gemma4.rope.dimension_count", global_rope_dim);
    NEED_U32("gemma4.rope.dimension_count_swa", local_rope_dim);
    NEED_U32("gemma4.attention.shared_kv_layers", shared_kv_layers);
    NEED_U32("gemma4.embedding_length_per_layer_input", per_layer_input);
    NEED_U32("tokenizer.ggml.bos_token_id", bos_id);
    NEED_U32("tokenizer.ggml.eos_token_id", eos_id);
    NEED_U32("tokenizer.ggml.unknown_token_id", unk_id);
    NEED_U32("tokenizer.ggml.padding_token_id", pad_id);
    NEED_U32("tokenizer.ggml.mask_token_id", mask_id);
    NEED_F32("gemma4.rope.freq_base", global_rope_base);
    NEED_F32("gemma4.rope.freq_base_swa", local_rope_base);
    NEED_F32("gemma4.attention.layer_norm_rms_epsilon", rms_epsilon);
    NEED_F32("gemma4.final_logit_softcapping", final_logit_softcap);
#undef NEED_U32
#undef NEED_F32

    if (c->n_layer > G4_MAX_LAYERS)
        return fail(err, n, "layer count exceeds native backend limit");
    const G4GgufKV *pattern = g4_gguf_find_key(g, "gemma4.attention.sliding_window_pattern");
    const G4GgufKV *heads = g4_gguf_find_key(g, "gemma4.attention.head_count_kv");
    const G4GgufKV *tokens = g4_gguf_find_key(g, "tokenizer.ggml.tokens");
    if (!pattern || pattern->type != G4_GGUF_ARRAY ||
        pattern->elem_type != G4_GGUF_BOOL || pattern->count != c->n_layer)
        return fail(err, n, "invalid sliding-window layer pattern metadata");
    if (!heads || heads->type != G4_GGUF_ARRAY ||
        heads->elem_type != G4_GGUF_I32 || heads->count != c->n_layer)
        return fail(err, n, "invalid per-layer KV head metadata");
    if (!tokens || tokens->type != G4_GGUF_ARRAY ||
        tokens->elem_type != G4_GGUF_STRING || tokens->count > UINT32_MAX)
        return fail(err, n, "invalid tokenizer vocabulary metadata");
    c->vocab_size = (uint32_t)tokens->count;
    for (uint32_t i = 0; i < c->n_layer; i++) {
        int32_t kv = 0;
        if (g4_gguf_get_array_bool(g, pattern->key, i, &c->is_local[i]) ||
            g4_gguf_get_array_i32(g, heads->key, i, &kv) || kv < 0)
            return fail(err, n, "cannot decode per-layer attention metadata");
        c->n_kv_head[i] = (uint32_t)kv;
    }
    if (g4_gguf_get_bool(g, "tokenizer.ggml.add_space_prefix", &c->add_space_prefix) ||
        g4_gguf_get_bool(g, "tokenizer.ggml.add_bos_token", &c->add_bos))
        return fail(err, n, "missing or invalid tokenizer policy metadata");
    return g4_config_validate_26b(c, err, n);
}
