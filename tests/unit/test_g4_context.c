/* SPDX-License-Identifier: Apache-2.0 */
#include "g4_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    G4Runtime rt;
    memset(&rt, 0, sizeof rt);
    rt.global_context = 8;
    rt.position = 42;
    rt.model.config.n_layer = 2;
    rt.model.config.is_local[0] = 0;
    rt.model.config.is_local[1] = 1;
    for (uint32_t layer = 0; layer < 2; layer++) {
        G4KVCache *kv = &rt.cache[layer];
        kv->capacity = 8; kv->count = 6; kv->n_kv_head = 1; kv->head_dim = 2;
        kv->k = (float *)malloc(16 * sizeof(float));
        kv->v = (float *)malloc(16 * sizeof(float));
        if (!kv->k || !kv->v) return 1;
        for (int i = 0; i < 16; i++) {
            kv->k[i] = (float)(layer * 100 + i);
            kv->v[i] = (float)(layer * 1000 + i);
        }
    }

    int bad = g4_runtime_context_used(&rt) != 6 ||
              g4_runtime_trim_context(&rt, 3) ||
              g4_runtime_context_used(&rt) != 3 || rt.position != 42 ||
              rt.cache[0].k[0] != 6.0f || rt.cache[0].k[5] != 11.0f ||
              rt.cache[0].v[0] != 6.0f || rt.cache[0].v[5] != 11.0f ||
              rt.cache[1].k[0] != 100.0f ||
              !g4_runtime_trim_context(&rt, 9);
    g4_runtime_reset(&rt);
    bad |= rt.position != 0 || g4_runtime_context_used(&rt) != 0;
    free(rt.cache[0].k); free(rt.cache[0].v);
    free(rt.cache[1].k); free(rt.cache[1].v);
    if (bad) {
        fputs("Gemma 4 rolling context test failed\n", stderr);
        return 1;
    }
    puts("GEMMA4 ROLLING CONTEXT PASSED");
    return 0;
}
