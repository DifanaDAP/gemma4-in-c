/* SPDX-License-Identifier: Apache-2.0 */
#include "g4_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(void)
{
    fputs("usage: g4-tokenize MODEL.gguf TEXT [--chat] [--no-bos] [--system TEXT]\n",
          stderr);
}

int main(int argc, char **argv)
{
    if (argc < 3) { usage(); return 2; }
    int chat = 0, add_bos = 1;
    const char *system = NULL;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--chat")) chat = 1;
        else if (!strcmp(argv[i], "--no-bos")) add_bos = 0;
        else if (!strcmp(argv[i], "--system") && i + 1 < argc) system = argv[++i];
        else { usage(); return 2; }
    }
    if (system && !chat) {
        fputs("g4-tokenize: --system requires --chat\n", stderr);
        return 2;
    }

    G4Gguf gguf;
    G4Tokenizer tokenizer;
    G4TokenList tokens = {0};
    if (g4_gguf_open(&gguf, argv[1])) return 1;
    if (g4_tokenizer_init(&tokenizer, &gguf)) { g4_gguf_close(&gguf); return 1; }
    const int failed = chat
        ? g4_tokenizer_encode_chat(&tokenizer, argv[2], system, &tokens)
        : g4_tokenizer_encode_text(&tokenizer, argv[2], add_bos, &tokens);
    if (failed) {
        fputs("g4-tokenize: encoding failed\n", stderr);
        g4_token_list_free(&tokens); g4_tokenizer_free(&tokenizer);
        g4_gguf_close(&gguf); return 1;
    }

    putchar('[');
    for (size_t i = 0; i < tokens.count; i++)
        printf("%s%u", i ? ", " : "", tokens.ids[i]);
    puts("]");
    fputs("decoded: ", stdout);
    for (size_t i = 0; i < tokens.count; i++) {
        char *piece = NULL;
        size_t n = 0;
        if (g4_tokenizer_decode_piece(&tokenizer, tokens.ids[i], 1, &piece, &n)) {
            fputs("\ndecode failed\n", stderr);
            g4_token_list_free(&tokens); g4_tokenizer_free(&tokenizer);
            g4_gguf_close(&gguf); return 1;
        }
        fwrite(piece, 1, n, stdout);
        free(piece);
    }
    putchar('\n');

    g4_token_list_free(&tokens);
    g4_tokenizer_free(&tokenizer);
    g4_gguf_close(&gguf);
    return 0;
}
