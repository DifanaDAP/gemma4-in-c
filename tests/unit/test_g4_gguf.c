/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L

#include "g4_gguf.h"
#include "g4_store.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void p8(FILE *f, uint8_t v) { fwrite(&v, 1, 1, f); }
static void p16(FILE *f, uint16_t v)
{
    p8(f, (uint8_t)v); p8(f, (uint8_t)(v >> 8));
}
static void p32(FILE *f, uint32_t v)
{
    for (int i = 0; i < 4; i++) p8(f, (uint8_t)(v >> (8 * i)));
}
static void p64(FILE *f, uint64_t v)
{
    for (int i = 0; i < 8; i++) p8(f, (uint8_t)(v >> (8 * i)));
}
static void pstr(FILE *f, const char *s)
{
    p64(f, strlen(s)); fwrite(s, 1, strlen(s), f);
}
static void pad(FILE *f, size_t alignment)
{
    long n = ftell(f);
    while ((size_t)n % alignment) { p8(f, 0); n++; }
}

static int make_fixture(char path[64])
{
    strcpy(path, "/tmp/g4-gguf-XXXXXX");
    int fd = mkstemp(path);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "wb");
    if (!f) { close(fd); unlink(path); return -1; }

    fwrite("GGUF", 1, 4, f);
    p32(f, 3);  /* version */
    p64(f, 2);  /* tensors */
    p64(f, 7);  /* metadata */

    pstr(f, "general.alignment"); p32(f, G4_GGUF_U32); p32(f, 32);
    pstr(f, "general.architecture"); p32(f, G4_GGUF_STRING); pstr(f, "gemma4");
    pstr(f, "gemma4.block_count"); p32(f, G4_GGUF_U32); p32(f, 30);
    pstr(f, "tokenizer.ggml.tokens"); p32(f, G4_GGUF_ARRAY);
    p32(f, G4_GGUF_STRING); p64(f, 2); pstr(f, "a"); pstr(f, "b");
    pstr(f, "test.i32s"); p32(f, G4_GGUF_ARRAY);
    p32(f, G4_GGUF_I32); p64(f, 3); p32(f, 7); p32(f, UINT32_MAX); p32(f, 42);
    pstr(f, "test.f32s"); p32(f, G4_GGUF_ARRAY);
    p32(f, G4_GGUF_F32); p64(f, 2);
    union { float f; uint32_t u; } f0 = {1.25f}, f1 = {-3.5f};
    p32(f, f0.u); p32(f, f1.u);
    pstr(f, "test.bools"); p32(f, G4_GGUF_ARRAY);
    p32(f, G4_GGUF_BOOL); p64(f, 3); p8(f, 1); p8(f, 0); p8(f, 1);

    pstr(f, "token_embd.weight"); p32(f, 2); p64(f, 32); p64(f, 2);
    p32(f, G4_GGML_Q4_0); p64(f, 0);
    pstr(f, "output_norm.weight"); p32(f, 1); p64(f, 2);
    p32(f, G4_GGML_F32); p64(f, 64);

    pad(f, 32);
    for (int i = 0; i < 2; i++) {
        p16(f, 0x3c00);
        for (int j = 0; j < 16; j++) p8(f, 0x88);
    }
    pad(f, 32);
    union { float f; uint32_t u; } a = {1.5f}, b = {-2.25f};
    p32(f, a.u); p32(f, b.u);
    if (fclose(f)) { unlink(path); return -1; }
    return 0;
}

int main(void)
{
    char path[64];
    if (make_fixture(path)) { fprintf(stderr, "could not create GGUF fixture\n"); return 1; }

    G4Gguf g;
    if (g4_gguf_open(&g, path)) { unlink(path); return 1; }
    int bad = 0;
    const char *arch = NULL;
    uint32_t layers = 0;
    if (g.version != 3 || g.alignment != 32 || g.n_tensor != 2 || g.n_kv != 7) bad++;
    if (g4_gguf_get_string(&g, "general.architecture", &arch) || strcmp(arch, "gemma4")) bad++;
    if (g4_gguf_get_u32(&g, "gemma4.block_count", &layers) || layers != 30) bad++;

    const G4GgufKV *tokens = g4_gguf_find_key(&g, "tokenizer.ggml.tokens");
    if (!tokens || tokens->type != G4_GGUF_ARRAY ||
        tokens->elem_type != G4_GGUF_STRING || tokens->count != 2) bad++;
    char **token_text = NULL;
    size_t token_count = 0;
    if (g4_gguf_load_string_array(&g, "tokenizer.ggml.tokens", &token_text,
                                  &token_count) || token_count != 2 ||
        strcmp(token_text[0], "a") || strcmp(token_text[1], "b")) bad++;
    g4_gguf_free_string_array(token_text, token_count);

    int32_t i32 = 0;
    float f32 = 0.0f;
    int flag = -1;
    if (g4_gguf_get_array_i32(&g, "test.i32s", 1, &i32) || i32 != -1) bad++;
    if (g4_gguf_get_array_f32(&g, "test.f32s", 1, &f32) || f32 != -3.5f) bad++;
    if (g4_gguf_get_array_bool(&g, "test.bools", 1, &flag) || flag != 0) bad++;
    if (g4_gguf_get_array_bool(&g, "test.bools", 3, &flag) != -1) bad++;

    const G4GgufTensor *emb = g4_gguf_find_tensor(&g, "token_embd.weight");
    const G4GgufTensor *norm = g4_gguf_find_tensor(&g, "output_norm.weight");
    if (!emb || emb->n_dims != 2 || emb->dim[0] != 32 || emb->dim[1] != 2 ||
        emb->type != G4_GGML_Q4_0 || emb->nbytes != 36) bad++;
    if (!norm || norm->nbytes != 8 || norm->rel_off != 64) bad++;

    float values[2] = {0};
    if (!norm || g4_gguf_read(&g, norm, 0, values, sizeof values) != (int64_t)sizeof values ||
        values[0] != 1.5f || values[1] != -2.25f) bad++;
    if (norm && g4_gguf_read(&g, norm, 4, values, 8) != -1) bad++;

    G4Store store;
    if (g4_store_init(&store, &g) || !norm || g4_store_load(&store, norm)) bad++;
    else {
        const float *resident = (const float *)g4_store_get(&store, norm);
        if (!resident || resident[0] != 1.5f || resident[1] != -2.25f ||
            store.bytes != 8) bad++;
    }
    g4_store_free(&store);

    g4_gguf_close(&g);
    unlink(path);
    if (bad) { fprintf(stderr, "GGUF self-checks failed: %d\n", bad); return 1; }
    puts("GEMMA4 GGUF READER PASSED");
    return 0;
}
