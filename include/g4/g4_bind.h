/* SPDX-License-Identifier: Apache-2.0 */
#ifndef G4_BIND_H
#define G4_BIND_H

#include "g4_config.h"

typedef struct {
    const G4GgufTensor *attn_norm, *attn_q, *attn_k, *attn_v;
    const G4GgufTensor *attn_q_norm, *attn_k_norm, *attn_out, *post_attn_norm;
    const G4GgufTensor *dense_norm, *dense_gate, *dense_up, *dense_down;
    const G4GgufTensor *dense_post_norm;
    const G4GgufTensor *moe_norm, *router_scale, *router_weight;
    const G4GgufTensor *expert_gate_up, *expert_down, *expert_down_scale;
    const G4GgufTensor *moe_post_norm, *ffw_post_norm, *layer_scale;
} G4LayerIndex;

typedef struct {
    G4Config config;
    const G4GgufTensor *token_embedding, *output_norm, *rope_freqs;
    G4LayerIndex layer[G4_MAX_LAYERS];
    uint64_t resident_bytes;       /* all non-embedding, non-expert tensors */
    uint64_t embedding_bytes;      /* tied input embedding / output matrix */
    uint64_t expert_file_bytes;    /* all 128 experts in all layers */
    uint64_t active_expert_io;     /* top-8 expert bytes read for one token */
} G4ModelIndex;

/* Bind every execution tensor and reject missing, renamed, mistyped, or misshaped
 * weights. No tensor data is read by this operation. */
int g4_bind_26b(const G4Gguf *g, G4ModelIndex *model,
                char *err, size_t err_size);

#endif /* G4_BIND_H */
