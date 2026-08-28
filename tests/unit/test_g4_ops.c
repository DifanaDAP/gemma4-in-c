/* SPDX-License-Identifier: Apache-2.0 */
#include "g4_ops.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int close_(float a, float b, float tol) { return fabsf(a - b) <= tol; }

int main(void)
{
    struct { uint16_t h; float f; } half[] = {
        { 0x0000, 0.0f }, { 0x3c00, 1.0f }, { 0xc000, -2.0f },
        { 0x3800, 0.5f }, { 0x7bff, 65504.0f }, { 0x0001, 5.96046448e-8f }
    };
    for (size_t i = 0; i < sizeof half / sizeof *half; i++) {
        float got = g4_fp16_to_f32(half[i].h);
        if (!close_(got, half[i].f, fabsf(half[i].f) * 1e-7f + 1e-12f)) {
            fprintf(stderr, "fp16 case %zu: got %.9g expected %.9g\n", i, got, half[i].f);
            return 1;
        }
    }

    float x[32], y[2] = {0};
    for (int i = 0; i < 32; i++) x[i] = (float)(i + 1);
    G4BlockQ4_0 w[2];
    memset(w, 0, sizeof w);
    w[0].d = 0x3c00; /* 1.0 */
    w[1].d = 0x3800; /* 0.5 */
    for (int i = 0; i < 16; i++) {
        /* Row zero deliberately differs in its low and high halves. This catches the
         * tempting but wrong adjacent-nibble interpretation of GGUF Q4_0. */
        w[0].qs[i] = (uint8_t)(((15 - i) << 4) | i);
        w[1].qs[i] = 0x99; /* both quant values are +1 */
    }
    g4_matvec_q4_0(y, x, w, 32, 2);
    if (!close_(y[0], -264.0f, 1e-5f) || !close_(y[1], 264.0f, 1e-5f)) {
        fprintf(stderr, "q4_0: got [%.9g, %.9g], expected [-264, 264]\n", y[0], y[1]);
        return 1;
    }

    float x6[256], y6[2] = {0};
    G4BlockQ6K w6[2];
    for (int i = 0; i < 256; i++) x6[i] = (float)(i + 1);
    memset(w6, 0, sizeof w6);
    w6[0].d = 0x3c00; /* 1.0 */
    w6[1].d = 0x3800; /* 0.5 */
    memset(w6[0].ql, 0x11, sizeof w6[0].ql); /* q = 33 -> +1 */
    memset(w6[0].qh, 0xaa, sizeof w6[0].qh);
    memset(w6[0].scales, 1, sizeof w6[0].scales);
    memset(w6[1].ql, 0xff, sizeof w6[1].ql); /* q = 31 -> -1 */
    memset(w6[1].qh, 0x55, sizeof w6[1].qh);
    memset(w6[1].scales, 1, sizeof w6[1].scales);
    g4_matvec_q6_k(y6, x6, w6, 256, 2);
    if (!close_(y6[0], 32896.0f, 1e-4f) || !close_(y6[1], -16448.0f, 1e-4f)) {
        fprintf(stderr, "q6_k: got [%.9g, %.9g], expected [32896, -16448]\n",
                y6[0], y6[1]);
        return 1;
    }
    float deq[256];
    g4_dequant_row_q6_k(deq, &w6[0], 256);
    for (int i = 0; i < 256; i++) if (deq[i] != 1.0f) {
        fprintf(stderr, "q6_k dequant element %d: %.9g\n", i, deq[i]);
        return 1;
    }

    /* Non-uniform real-width rows catch nibble, scale-group, and AVX lane mistakes
     * that the all-ones case above cannot distinguish. Dequantize-then-dot is an
     * independent oracle for the packed matvec path. */
    enum { Q6_REAL_WIDTH = 2816, Q6_BLOCKS = Q6_REAL_WIDTH / 256, Q6_ROWS = 3 };
    float x6_real[Q6_REAL_WIDTH], got6[Q6_ROWS], unpacked[Q6_REAL_WIDTH];
    G4BlockQ6K varied[Q6_ROWS * Q6_BLOCKS];
    for (int i = 0; i < Q6_REAL_WIDTH; i++)
        x6_real[i] = (float)((i * 37) % 101 - 50) / 17.0f;
    for (size_t i = 0; i < sizeof varied; i++)
        ((unsigned char *)varied)[i] = (unsigned char)(i * 29 + 17);
    for (int i = 0; i < Q6_ROWS * Q6_BLOCKS; i++) {
        varied[i].d = i % 2 ? 0x3800 : 0x3c00;
        for (int j = 0; j < 16; j++) varied[i].scales[j] = (int8_t)((i + j) % 9 - 4);
    }
    g4_matvec_q6_k(got6, x6_real, varied, Q6_REAL_WIDTH, Q6_ROWS);
    for (int row = 0; row < Q6_ROWS; row++) {
        g4_dequant_row_q6_k(unpacked, varied + row * Q6_BLOCKS, Q6_REAL_WIDTH);
        double expected = 0.0;
        for (int i = 0; i < Q6_REAL_WIDTH; i++)
            expected += (double)unpacked[i] * x6_real[i];
        if (!close_(got6[row], (float)expected, fabsf((float)expected) * 2e-6f + 1e-3f)) {
            fprintf(stderr, "q6_k varied row %d: got %.9g expected %.9g\n",
                    row, got6[row], (float)expected);
            return 1;
        }
    }

    const float f32w[6] = {1, 2, 3, -1, 0.5f, 4};
    const float f32x[3] = {2, -1, 0.5f};
    float f32y[2];
    g4_matvec_f32(f32y, f32x, f32w, 3, 2);
    if (f32y[0] != 1.5f || f32y[1] != -0.5f) {
        fputs("f32 router matvec mismatch\n", stderr);
        return 1;
    }

    const float norm_x[2] = {1.0f, 2.0f}, norm_scale[2] = {2.0f, 0.5f};
    float norm_y[2];
    g4_rmsnorm(norm_y, norm_x, norm_scale, 2, 0.0f);
    if (!close_(norm_y[0], 1.26491106f, 2e-6f) ||
        !close_(norm_y[1], 0.63245553f, 2e-6f)) {
        fprintf(stderr, "rmsnorm: got [%.9g, %.9g]\n", norm_y[0], norm_y[1]);
        return 1;
    }
    if (!close_(g4_gelu(1.0f), 0.841192f, 2e-6f) ||
        !close_(g4_gelu(-1.0f), -0.158808f, 2e-6f)) {
        fputs("GELU approximation mismatch\n", stderr);
        return 1;
    }

    const float router_logits[5] = {1.0f, 4.0f, 2.0f, 4.0f, 0.0f};
    uint32_t selected[3];
    float routing[3];
    if (g4_topk_softmax(selected, routing, router_logits, 5, 3) ||
        selected[0] != 1 || selected[1] != 3 || selected[2] != 2 ||
        !close_(routing[0], 0.46831053f, 2e-6f) ||
        !close_(routing[1], 0.46831053f, 2e-6f) ||
        !close_(routing[2], 0.06337894f, 2e-6f)) {
        fputs("top-k router mismatch\n", stderr);
        return 1;
    }

    float rope[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    if (g4_rope(rope, 8, 4, 1, 10000.0f) ||
        !close_(rope[0], -3.6670526f, 2e-6f) ||
        !close_(rope[4], 3.5429825f, 2e-6f) ||
        !close_(rope[1], 1.3910062f, 2e-6f) ||
        !close_(rope[5], 6.1696911f, 2e-6f) ||
        rope[2] != 3.0f || rope[6] != 7.0f) {
        fputs("split-half partial RoPE mismatch\n", stderr);
        return 1;
    }

    float caps[2] = {30.0f, -60.0f};
    g4_softcap(caps, 2, 30.0f);
    if (!close_(caps[0], 22.847824f, 2e-5f) ||
        !close_(caps[1], -28.920827f, 2e-5f)) {
        fputs("final logit softcap mismatch\n", stderr);
        return 1;
    }

    puts("GEMMA4 NATIVE OPS PASSED");
    return 0;
}
