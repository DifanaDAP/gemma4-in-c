/* SPDX-License-Identifier: Apache-2.0 */
#include "g4_ops.h"

#include <math.h>
#include <stddef.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

typedef char g4_q4_block_must_be_18_bytes[(sizeof(G4BlockQ4_0) == 18) ? 1 : -1];
typedef char g4_q6_block_must_be_210_bytes[(sizeof(G4BlockQ6K) == 210) ? 1 : -1];

float g4_fp16_to_f32(uint16_t h)
{
    union { uint32_t u; float f; } v;
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    if (exp == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        int shift = 0;
        while (!(mant & 0x0400u)) { mant <<= 1; shift++; }
        mant &= 0x03ffu;
        exp = (uint32_t)(113 - shift);
    } else if (exp == 31) {
        v.u = sign | 0x7f800000u | mant << 13;
        return v.f;
    } else {
        exp += 112;
    }
    v.u = sign | exp << 23 | mant << 13;
    return v.f;
}

void g4_matvec_q4_0(float *y, const float *x, const void *weights,
                    int in, int out)
{
    if (!y || !x || !weights || in <= 0 || out <= 0 || in % G4_QK4_0) return;
    const G4BlockQ4_0 *w = (const G4BlockQ4_0 *)weights;
    const int blocks = in / G4_QK4_0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int row = 0; row < out; row++) {
#if defined(__AVX2__)
        __m256d vector_acc = _mm256_setzero_pd();
#else
        double acc = 0.0;
#endif
        const G4BlockQ4_0 *rw = w + (size_t)row * blocks;
        for (int b = 0; b < blocks; b++) {
            const float d = g4_fp16_to_f32(rw[b].d);
            const float *xb = x + (size_t)b * G4_QK4_0;
#if defined(__AVX2__)
            const __m256d scale = _mm256_set1_pd((double)d);
            const __m256i mask = _mm256_set1_epi32(15);
            const __m256i bias = _mm256_set1_epi32(8);
            for (int i = 0; i < G4_QK4_0 / 2; i += 8) {
                const __m128i bytes = _mm_loadl_epi64((const __m128i *)(rw[b].qs + i));
                const __m256i unpacked = _mm256_cvtepu8_epi32(bytes);
                const __m256i low = _mm256_sub_epi32(
                    _mm256_and_si256(unpacked, mask), bias);
                const __m256i high = _mm256_sub_epi32(
                    _mm256_srli_epi32(unpacked, 4), bias);
                const __m128i low_lo = _mm256_castsi256_si128(low);
                const __m128i low_hi = _mm256_extracti128_si256(low, 1);
                const __m128i high_lo = _mm256_castsi256_si128(high);
                const __m128i high_hi = _mm256_extracti128_si256(high, 1);
                vector_acc = _mm256_add_pd(vector_acc, _mm256_mul_pd(scale,
                    _mm256_mul_pd(_mm256_cvtepi32_pd(low_lo),
                                  _mm256_cvtps_pd(_mm_loadu_ps(xb + i)))));
                vector_acc = _mm256_add_pd(vector_acc, _mm256_mul_pd(scale,
                    _mm256_mul_pd(_mm256_cvtepi32_pd(low_hi),
                                  _mm256_cvtps_pd(_mm_loadu_ps(xb + i + 4)))));
                vector_acc = _mm256_add_pd(vector_acc, _mm256_mul_pd(scale,
                    _mm256_mul_pd(_mm256_cvtepi32_pd(high_lo),
                                  _mm256_cvtps_pd(_mm_loadu_ps(xb + i + 16)))));
                vector_acc = _mm256_add_pd(vector_acc, _mm256_mul_pd(scale,
                    _mm256_mul_pd(_mm256_cvtepi32_pd(high_hi),
                                  _mm256_cvtps_pd(_mm_loadu_ps(xb + i + 20)))));
            }
#else
            for (int i = 0; i < G4_QK4_0 / 2; i++) {
                const uint8_t q = rw[b].qs[i];
                acc += (double)(d * ((int)(q & 15) - 8)) * xb[i];
                acc += (double)(d * ((int)(q >> 4) - 8)) * xb[i + 16];
            }
#endif
        }
#if defined(__AVX2__)
        const __m128d lo = _mm256_castpd256_pd128(vector_acc);
        const __m128d hi = _mm256_extractf128_pd(vector_acc, 1);
        const __m128d sum = _mm_add_pd(lo, hi);
        double pair[2];
        _mm_storeu_pd(pair, sum);
        y[row] = (float)(pair[0] + pair[1]);
#else
        y[row] = (float)acc;
#endif
    }
}

#if defined(__AVX2__)
static inline __m256i q6_values(__m256i ql, __m256i qh, int low_shift,
                                int high_shift)
{
    const __m256i mask = _mm256_set1_epi32(15);
    const __m256i high_mask = _mm256_set1_epi32(3);
    const __m256i bias = _mm256_set1_epi32(32);
    const __m256i low = low_shift ? _mm256_srli_epi32(ql, 4)
                                  : _mm256_and_si256(ql, mask);
    const __m256i high = _mm256_slli_epi32(
        _mm256_and_si256(_mm256_srli_epi32(qh, high_shift), high_mask), 4);
    return _mm256_sub_epi32(_mm256_or_si256(low, high), bias);
}

static inline void q6_accumulate_8(__m256d *acc, __m256i q,
                                   const float *x, float scale)
{
    const __m128i q_lo = _mm256_castsi256_si128(q);
    const __m128i q_hi = _mm256_extracti128_si256(q, 1);
    const __m256d s = _mm256_set1_pd((double)scale);
    const __m256d x_lo = _mm256_cvtps_pd(_mm_loadu_ps(x));
    const __m256d x_hi = _mm256_cvtps_pd(_mm_loadu_ps(x + 4));
    *acc = _mm256_add_pd(*acc,
        _mm256_mul_pd(_mm256_mul_pd(_mm256_cvtepi32_pd(q_lo), x_lo), s));
    *acc = _mm256_add_pd(*acc,
        _mm256_mul_pd(_mm256_mul_pd(_mm256_cvtepi32_pd(q_hi), x_hi), s));
}

static double horizontal_sum_4(__m256d value)
{
    const __m128d lo = _mm256_castpd256_pd128(value);
    const __m128d hi = _mm256_extractf128_pd(value, 1);
    const __m128d sum = _mm_add_pd(lo, hi);
    double pair[2];
    _mm_storeu_pd(pair, sum);
    return pair[0] + pair[1];
}
#endif

static double dot_q6_block(const G4BlockQ6K *w, const float *x)
{
    const float d = g4_fp16_to_f32(w->d);
#if defined(__AVX2__)
    __m256d acc = _mm256_setzero_pd();
    const uint8_t *ql = w->ql;
    const uint8_t *qh = w->qh;
    const int8_t *sc = w->scales;
    for (int n = 0; n < G4_QK6_K; n += 128) {
        for (int l = 0; l < 32; l += 8) {
            const int is = l / 16;
            const __m128i ql0_bytes = _mm_loadl_epi64((const __m128i *)(ql + l));
            const __m128i ql1_bytes = _mm_loadl_epi64((const __m128i *)(ql + l + 32));
            const __m128i qh_bytes = _mm_loadl_epi64((const __m128i *)(qh + l));
            const __m256i ql0 = _mm256_cvtepu8_epi32(ql0_bytes);
            const __m256i ql1 = _mm256_cvtepu8_epi32(ql1_bytes);
            const __m256i high = _mm256_cvtepu8_epi32(qh_bytes);
            q6_accumulate_8(&acc, q6_values(ql0, high, 0, 0),
                            x + n + l, d * sc[is]);
            q6_accumulate_8(&acc, q6_values(ql1, high, 0, 2),
                            x + n + l + 32, d * sc[is + 2]);
            q6_accumulate_8(&acc, q6_values(ql0, high, 1, 4),
                            x + n + l + 64, d * sc[is + 4]);
            q6_accumulate_8(&acc, q6_values(ql1, high, 1, 6),
                            x + n + l + 96, d * sc[is + 6]);
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
    return horizontal_sum_4(acc);
#else
    double acc = 0.0;
    const uint8_t *ql = w->ql;
    const uint8_t *qh = w->qh;
    const int8_t *sc = w->scales;
    for (int n = 0; n < G4_QK6_K; n += 128) {
        for (int l = 0; l < 32; l++) {
            const int is = l / 16;
            const int q1 = ((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32;
            const int q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            acc += (double)(d * sc[is]) * q1 * x[n + l];
            acc += (double)(d * sc[is + 2]) * q2 * x[n + l + 32];
            acc += (double)(d * sc[is + 4]) * q3 * x[n + l + 64];
            acc += (double)(d * sc[is + 6]) * q4 * x[n + l + 96];
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
    return acc;
#endif
}

static void dequant_q6_block(float *y, const G4BlockQ6K *w)
{
    const float d = g4_fp16_to_f32(w->d);
    const uint8_t *ql = w->ql;
    const uint8_t *qh = w->qh;
    const int8_t *sc = w->scales;
    for (int n = 0; n < G4_QK6_K; n += 128) {
        for (int l = 0; l < 32; l++) {
            const int is = l / 16;
            const int q1 = ((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32;
            const int q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[n + l] = d * sc[is] * q1;
            y[n + l + 32] = d * sc[is + 2] * q2;
            y[n + l + 64] = d * sc[is + 4] * q3;
            y[n + l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

void g4_matvec_q6_k(float *y, const float *x, const void *weights,
                    int in, int out)
{
    if (!y || !x || !weights || in <= 0 || out <= 0 || in % G4_QK6_K) return;
    const G4BlockQ6K *w = (const G4BlockQ6K *)weights;
    const int blocks = in / G4_QK6_K;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int row = 0; row < out; row++) {
        double acc = 0.0;
        const G4BlockQ6K *rw = w + (size_t)row * blocks;
        for (int b = 0; b < blocks; b++)
            acc += dot_q6_block(&rw[b], x + (size_t)b * G4_QK6_K);
        y[row] = (float)acc;
    }
}

void g4_dequant_row_q6_k(float *y, const void *weights, int n)
{
    if (!y || !weights || n <= 0 || n % G4_QK6_K) return;
    const G4BlockQ6K *w = (const G4BlockQ6K *)weights;
    for (int b = 0; b < n / G4_QK6_K; b++)
        dequant_q6_block(y + (size_t)b * G4_QK6_K, &w[b]);
}

void g4_matvec_f32(float *y, const float *x, const float *weights,
                   int in, int out)
{
    if (!y || !x || !weights || in <= 0 || out <= 0) return;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int row = 0; row < out; row++) {
        double acc = 0.0;
        const float *w = weights + (size_t)row * in;
        for (int i = 0; i < in; i++) acc += (double)w[i] * x[i];
        y[row] = (float)acc;
    }
}

void g4_rmsnorm(float *y, const float *x, const float *scale, int n, float eps)
{
    if (!y || !x || n <= 0 || eps < 0.0f) return;
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)x[i] * x[i];
    const float inv_rms = 1.0f / sqrtf((float)(sum / n) + eps);
    if (scale) {
        for (int i = 0; i < n; i++) y[i] = x[i] * inv_rms * scale[i];
    } else {
        for (int i = 0; i < n; i++) y[i] = x[i] * inv_rms;
    }
}

float g4_gelu(float x)
{
    const float c = 0.7978845608028654f; /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

void g4_softcap(float *x, int n, float cap)
{
    if (!x || n <= 0 || cap <= 0.0f) return;
    for (int i = 0; i < n; i++) x[i] = cap * tanhf(x[i] / cap);
}

int g4_topk_softmax(uint32_t *indices, float *weights,
                    const float *logits, int n, int k)
{
    if (!indices || !weights || !logits || n <= 0 || k <= 0 || k > n) return -1;
    for (int i = 0; i < k; i++) { indices[i] = UINT32_MAX; weights[i] = -INFINITY; }
    for (int i = 0; i < n; i++) {
        int at = k;
        for (int j = 0; j < k; j++) {
            if (logits[i] > weights[j] ||
                (logits[i] == weights[j] && (uint32_t)i < indices[j])) {
                at = j;
                break;
            }
        }
        if (at == k) continue;
        for (int j = k - 1; j > at; j--) {
            weights[j] = weights[j - 1];
            indices[j] = indices[j - 1];
        }
        weights[at] = logits[i];
        indices[at] = (uint32_t)i;
    }
    const float max_logit = weights[0];
    double sum = 0.0;
    for (int i = 0; i < k; i++) {
        weights[i] = expf(weights[i] - max_logit);
        sum += weights[i];
    }
    if (!(sum > 0.0) || !isfinite(sum)) return -1;
    const float inv_sum = (float)(1.0 / sum);
    for (int i = 0; i < k; i++) weights[i] *= inv_sum;
    return 0;
}

int g4_rope(float *x, int head_dim, int rotated_dim,
            uint64_t position, float base_frequency)
{
    if (!x || head_dim <= 0 || head_dim % 2 || rotated_dim < 0 ||
        rotated_dim > head_dim || rotated_dim % 2 || base_frequency <= 0.0f)
        return -1;
    const int half = head_dim / 2;
    const int pairs = rotated_dim / 2;
    for (int i = 0; i < pairs; i++) {
        const float exponent = 2.0f * i / head_dim;
        const double timescale = pow((double)base_frequency, exponent);
        const double angle = (double)position / timescale;
        const float s = (float)sin(angle), c = (float)cos(angle);
        const float a = x[i], b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
    return 0;
}
