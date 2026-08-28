/* SPDX-License-Identifier: Apache-2.0 */
#ifndef G4_GPU_H
#define G4_GPU_H

#include <stddef.h>
#include <stdint.h>

typedef struct G4Gpu G4Gpu;

/* The implementation loads OpenCL dynamically. On NVIDIA this uses the installed
 * driver directly, so neither the CUDA toolkit nor OpenCL development headers are
 * runtime requirements. */
int g4_gpu_create(G4Gpu **gpu, uint32_t dim, uint32_t expert_ff, uint32_t top_k,
                  size_t gate_bytes, size_t down_bytes,
                  char *error, size_t error_size);
void g4_gpu_destroy(G4Gpu *gpu);
const char *g4_gpu_name(const G4Gpu *gpu);

/* Run all routed Q4_0 experts for one layer and return their weighted sum. */
int g4_gpu_run_experts(G4Gpu *gpu, float *output, const float *input,
                       const void *packed_gate, const void *packed_down,
                       const float *mix, char *error, size_t error_size);

/* Optional per-layer VRAM cache. The returned capacity is uniform across layers. */
int g4_gpu_cache_configure(G4Gpu *gpu, uint32_t layers, uint64_t budget_bytes,
                           uint32_t *slots_per_layer, size_t *allocated_bytes,
                           char *error, size_t error_size);
int g4_gpu_cache_store(G4Gpu *gpu, uint32_t layer, uint32_t slot,
                       const void *gate, const void *down,
                       char *error, size_t error_size);
int g4_gpu_run_cached_experts(G4Gpu *gpu, uint32_t layer, const uint32_t *slots,
                              float *output, const float *input, const float *mix,
                              char *error, size_t error_size);

#endif /* G4_GPU_H */
