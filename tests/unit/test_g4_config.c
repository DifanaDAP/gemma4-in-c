/* SPDX-License-Identifier: Apache-2.0 */
#include "g4_config.h"

#include <stdio.h>
#include <string.h>

static G4Config valid_config(void)
{
    G4Config c;
    memset(&c, 0, sizeof c);
    c.n_layer = 30; c.context = 262144; c.dim = 2816; c.dense_ff = 2112;
    c.n_head = 16; c.n_expert = 128; c.n_expert_used = 8; c.expert_ff = 704;
    c.global_key_dim = 512; c.global_value_dim = 512;
    c.local_key_dim = 256; c.local_value_dim = 256; c.sliding_window = 1024;
    c.global_rope_dim = 512; c.local_rope_dim = 256;
    c.vocab_size = 262144;
    c.bos_id = 2; c.eos_id = 1; c.unk_id = 3; c.mask_id = 4;
    c.global_rope_base = 1000000.0f; c.local_rope_base = 10000.0f;
    c.rms_epsilon = 1e-6f; c.final_logit_softcap = 30.0f; c.add_bos = 1;
    for (uint32_t i = 0; i < c.n_layer; i++) {
        c.is_local[i] = i % 6 != 5;
        c.n_kv_head[i] = c.is_local[i] ? 8 : 2;
    }
    return c;
}

int main(void)
{
    char err[192];
    G4Config c = valid_config();
    if (g4_config_validate_26b(&c, err, sizeof err)) {
        fprintf(stderr, "valid config rejected: %s\n", err);
        return 1;
    }
    c.n_expert_used = 4;
    if (!g4_config_validate_26b(&c, err, sizeof err)) {
        fputs("invalid top-k accepted\n", stderr);
        return 1;
    }
    c = valid_config();
    c.is_local[5] = 1;
    if (!g4_config_validate_26b(&c, err, sizeof err)) {
        fputs("invalid attention pattern accepted\n", stderr);
        return 1;
    }
    c = valid_config();
    c.n_kv_head[0] = 2;
    if (!g4_config_validate_26b(&c, err, sizeof err)) {
        fputs("invalid local KV head count accepted\n", stderr);
        return 1;
    }
    puts("GEMMA4 26B-A4B CONFIG PASSED");
    return 0;
}
