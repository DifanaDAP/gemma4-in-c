/* SPDX-License-Identifier: Apache-2.0 */
#ifndef G4_STORE_H
#define G4_STORE_H

#include "g4_bind.h"

/* Resident tensor table indexed exactly like G4Gguf.tensor. Expert matrices are kept
 * out of this table and read as selected slices by g4_read_expert_batch. */
typedef struct {
    const G4Gguf *gguf;
    void **data;
    uint64_t bytes;
} G4Store;

int   g4_store_init(G4Store *store, const G4Gguf *g);
void  g4_store_free(G4Store *store);
int   g4_store_load(G4Store *store, const G4GgufTensor *tensor);
void *g4_store_get(const G4Store *store, const G4GgufTensor *tensor);

/* Load the 0.905 GiB trunk. include_embedding adds the 0.564 GiB tied matrix. */
int g4_store_load_resident(G4Store *store, const G4ModelIndex *model,
                           int include_embedding);

/* Read the selected packed expert slices. Buffers hold k consecutive slices and must
 * be at least k*g4_expert_{gate_up,down}_bytes(layer) bytes. */
uint64_t g4_expert_gate_up_bytes(const G4LayerIndex *layer, uint32_t n_expert);
uint64_t g4_expert_down_bytes(const G4LayerIndex *layer, uint32_t n_expert);
int g4_read_expert_batch(const G4Gguf *g, const G4LayerIndex *layer,
                         uint32_t n_expert, const uint32_t *experts, uint32_t k,
                         void *gate_up_buffer, void *down_buffer);

#endif /* G4_STORE_H */
