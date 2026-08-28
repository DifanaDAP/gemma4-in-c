/* SPDX-License-Identifier: Apache-2.0 */
#ifndef G4_CONFIG_H
#define G4_CONFIG_H

#include "g4_gguf.h"

#include <stddef.h>
#include <stdint.h>

#define G4_MAX_LAYERS 64

/* Execution-relevant architecture contract for the official Gemma 4 26B-A4B
 * checkpoint. Fixed-size layer arrays keep configuration loading allocation-free. */
typedef struct {
    uint32_t n_layer, context, dim, dense_ff, n_head;
    uint32_t n_expert, n_expert_used, expert_ff;
    uint32_t global_key_dim, global_value_dim;
    uint32_t local_key_dim, local_value_dim, sliding_window;
    uint32_t global_rope_dim, local_rope_dim;
    uint32_t shared_kv_layers, per_layer_input;
    uint32_t vocab_size;
    uint32_t bos_id, eos_id, unk_id, pad_id, mask_id;
    float global_rope_base, local_rope_base;
    float rms_epsilon, final_logit_softcap;
    int add_space_prefix, add_bos;
    int is_local[G4_MAX_LAYERS];
    uint32_t n_kv_head[G4_MAX_LAYERS];
} G4Config;

/* Load and strictly validate the exact 26B-A4B target. On failure, err contains a
 * short operator-facing reason when err_size is nonzero. */
int g4_config_load_26b(const G4Gguf *g, G4Config *cfg,
                       char *err, size_t err_size);

/* Exposed separately so tests can prove every invariant without a 14.4 GB fixture. */
int g4_config_validate_26b(const G4Config *cfg, char *err, size_t err_size);

#endif /* G4_CONFIG_H */
