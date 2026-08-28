/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L

#include "g4_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void p8(FILE *f, unsigned v) { fputc((int)(v & 255), f); }
static void p32(FILE *f, uint32_t v)
{
    for (int i = 0; i < 4; i++) p8(f, v >> (8 * i));
}
static void p64(FILE *f, uint64_t v)
{
    for (int i = 0; i < 8; i++) p8(f, (unsigned)(v >> (8 * i)));
}
static void pstr(FILE *f, const char *s)
{
    p64(f, strlen(s));
    fwrite(s, 1, strlen(s), f);
}

static int make_fixture(char path[64])
{
    static const char *tokens[] = {
        "<pad>", "<eos>", "<bos>", "<unk>", "a", "b", "ab", "▁",
        "c", "d", "▁c", "▁cd", "\n", "<0xC3>", "<0xA9>",
        "<|turn>", "<turn|>", "<|channel>", "<channel|>"
    };
    static const int types[] = {
        3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 6, 6, 3, 3, 3, 3
    };
    static const char *merges[] = {"a b", "▁ c", "▁c d"};

    strcpy(path, "/tmp/g4-tokenizer-XXXXXX");
    const int fd = mkstemp(path);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "wb");
    if (!f) { close(fd); unlink(path); return -1; }

    fwrite("GGUF", 1, 4, f); p32(f, 3); p64(f, 0); p64(f, 7);
    pstr(f, "tokenizer.ggml.model"); p32(f, G4_GGUF_STRING); pstr(f, "gemma4");
    pstr(f, "tokenizer.ggml.tokens"); p32(f, G4_GGUF_ARRAY);
    p32(f, G4_GGUF_STRING); p64(f, sizeof tokens / sizeof *tokens);
    for (size_t i = 0; i < sizeof tokens / sizeof *tokens; i++) pstr(f, tokens[i]);
    pstr(f, "tokenizer.ggml.token_type"); p32(f, G4_GGUF_ARRAY);
    p32(f, G4_GGUF_I32); p64(f, sizeof types / sizeof *types);
    for (size_t i = 0; i < sizeof types / sizeof *types; i++) p32(f, (uint32_t)types[i]);
    pstr(f, "tokenizer.ggml.merges"); p32(f, G4_GGUF_ARRAY);
    p32(f, G4_GGUF_STRING); p64(f, sizeof merges / sizeof *merges);
    for (size_t i = 0; i < sizeof merges / sizeof *merges; i++) pstr(f, merges[i]);
    pstr(f, "tokenizer.ggml.bos_token_id"); p32(f, G4_GGUF_U32); p32(f, 2);
    pstr(f, "tokenizer.ggml.eos_token_id"); p32(f, G4_GGUF_U32); p32(f, 1);
    pstr(f, "tokenizer.ggml.unknown_token_id"); p32(f, G4_GGUF_U32); p32(f, 3);
    if (fclose(f)) { unlink(path); return -1; }
    return 0;
}

static int expect_ids(const G4Tokenizer *t, const char *text, int bos,
                      const uint32_t *expected, size_t count)
{
    G4TokenList list = {0};
    const int bad = g4_tokenizer_encode_text(t, text, bos, &list) ||
                    list.count != count || memcmp(list.ids, expected, count * sizeof *expected);
    g4_token_list_free(&list);
    return bad;
}

int main(void)
{
    char path[64];
    if (make_fixture(path)) return 1;
    G4Gguf gguf;
    G4Tokenizer tokenizer;
    if (g4_gguf_open(&gguf, path) || g4_tokenizer_init(&tokenizer, &gguf)) {
        unlink(path);
        return 1;
    }
    int bad = 0;
    const uint32_t merged[] = {2, 6, 11};
    const uint32_t bytes[] = {13, 14};
    const uint32_t newline[] = {12};
    bad += expect_ids(&tokenizer, "ab cd", 1, merged, 3);
    bad += expect_ids(&tokenizer, "é", 0, bytes, 2);
    bad += expect_ids(&tokenizer, "\n", 0, newline, 1);

    G4TokenList history = {0};
    const G4ChatMessage valid_history[] = {
        {"system", "a"}, {"user", "b"}, {"assistant", "a"}, {"user", "b"}
    };
    if (g4_tokenizer_encode_messages(&tokenizer, valid_history, 4, &history) ||
        !history.count || history.ids[0] != tokenizer.bos_id ||
        history.ids[history.count - 1] != 18) bad++;
    g4_token_list_free(&history);

    G4TokenList rejected = {0};
    const G4ChatMessage bad_order[] = {
        {"assistant", "a"}, {"user", "b"}
    };
    if (!g4_tokenizer_encode_messages(&tokenizer, bad_order, 2, &rejected)) bad++;
    g4_token_list_free(&rejected);

    char *a = NULL, *b = NULL, *c = NULL;
    size_t na = 0, nb = 0, nc = 0;
    if (g4_tokenizer_decode_piece(&tokenizer, 6, 0, &a, &na) ||
        g4_tokenizer_decode_piece(&tokenizer, 11, 0, &b, &nb) ||
        g4_tokenizer_decode_piece(&tokenizer, 13, 0, &c, &nc) ||
        strcmp(a ? a : "", "ab") || strcmp(b ? b : "", " cd") ||
        nc != 1 || (unsigned char)c[0] != 0xc3) bad++;
    free(a); free(b); free(c);

    g4_tokenizer_free(&tokenizer);
    g4_gguf_close(&gguf);
    unlink(path);
    if (bad) { fprintf(stderr, "Gemma 4 tokenizer failures: %d\n", bad); return 1; }
    puts("GEMMA4 TOKENIZER PASSED");
    return 0;
}
