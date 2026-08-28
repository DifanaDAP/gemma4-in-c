/* SPDX-License-Identifier: Apache-2.0 */
#ifndef G4_OPS_H
#define G4_OPS_H

#include <stdint.h>

#define G4_QK4_0 32
#define G4_QK6_K 256

typedef struct {
    uint16_t d;
    uint8_t  qs[G4_QK4_0 / 2];
} G4BlockQ4_0;

typedef struct {
    uint8_t ql[G4_QK6_K / 2];
    uint8_t qh[G4_QK6_K / 4];
    int8_t  scales[G4_QK6_K / 16];
    uint16_t d;
} G4BlockQ6K;

float g4_fp16_to_f32(uint16_t h);

/* GGUF Q4_0 rows: one fp16 scale and 32 signed 4-bit values per block. */
void g4_matvec_q4_0(float *y, const float *x, const void *weights,
                    int in, int out);

/* GGUF Q6_K rows. Gemma 4 uses this format for the tied token embedding. */
void g4_matvec_q6_k(float *y, const float *x, const void *weights,
                    int in, int out);
void g4_dequant_row_q6_k(float *y, const void *weights, int n);

/* Row-major F32 matrix helper for the 128-way router. */
void g4_matvec_f32(float *y, const float *x, const float *weights,
                   int in, int out);

/* Scalar reference kernels used by both the token path and oracle fixtures. GGUF
 * Gemma 4 norm tensors already contain the direct multiplicative scale. */
void  g4_rmsnorm(float *y, const float *x, const float *scale, int n, float eps);
float g4_gelu(float x);
void  g4_softcap(float *x, int n, float cap);

/* Stable top-k routing. The returned weights are softmax-normalized over the selected
 * logits, equivalent to full softmax followed by Gemma's selected-weight renorm. */
int g4_topk_softmax(uint32_t *indices, float *weights,
                    const float *logits, int n, int k);

/* Split-half RoPE used by the Google reference. rotated_dim is 256 for local heads
 * and 128 (25% of a 512-wide global head) for the 26B-A4B target. */
int g4_rope(float *x, int head_dim, int rotated_dim,
            uint64_t position, float base_frequency);

#endif /* G4_OPS_H */
