/* SPDX-License-Identifier: Apache-2.0 */
/* Index a GGUF without loading its tensor data. Useful before attempting a full port. */
#include "g4_gguf.h"
#include "g4_config.h"
#include "g4_bind.h"

#include <stdio.h>
#include <string.h>

static const char *kv_type(uint32_t t)
{
    static const char *name[] = {
        "u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool",
        "string", "array", "u64", "i64", "f64"
    };
    return t < sizeof name / sizeof *name ? name[t] : "unknown";
}

static const char *tensor_type(uint32_t t)
{
    switch (t) {
    case G4_GGML_F32: return "F32";
    case G4_GGML_F16: return "F16";
    case G4_GGML_Q4_0: return "Q4_0";
    case G4_GGML_Q8_0: return "Q8_0";
    case G4_GGML_Q2_K: return "Q2_K";
    case G4_GGML_Q3_K: return "Q3_K";
    case G4_GGML_Q4_K: return "Q4_K";
    case G4_GGML_Q5_K: return "Q5_K";
    case G4_GGML_Q6_K: return "Q6_K";
    case G4_GGML_Q8_K: return "Q8_K";
    case G4_GGML_I8: return "I8";
    case G4_GGML_I16: return "I16";
    case G4_GGML_I32: return "I32";
    case G4_GGML_I64: return "I64";
    case G4_GGML_F64: return "F64";
    case G4_GGML_BF16: return "BF16";
    default: return "unsupported";
    }
}

static void print_string(const char *s)
{
    size_t n = strlen(s), shown = n < 100 ? n : 100;
    putchar(' ');
    for (size_t i = 0; i < shown; i++) {
        unsigned char c = (unsigned char)s[i];
        putchar(c >= 0x20 && c != 0x7f ? c : ' ');
    }
    if (shown < n) printf("... (%zu bytes)", n);
}

int main(int argc, char **argv)
{
    int show_tensors = argc == 3 && !strcmp(argv[2], "--tensors");
    int show_template = argc == 3 && !strcmp(argv[2], "--chat-template");
    if (argc < 2 || argc > 3 || (argc == 3 && !show_tensors && !show_template)) {
        fprintf(stderr, "usage: g4-inspect MODEL.gguf [--tensors|--chat-template]\n");
        return 2;
    }
    G4Gguf g;
    if (g4_gguf_open(&g, argv[1])) return 1;

    printf("GGUF v%u, %zu metadata entries, %zu tensors\n", g.version, g.n_kv, g.n_tensor);
    printf("alignment %u, data offset %llu, file %.3f GiB\n",
           g.alignment, (unsigned long long)g.data_off,
           (double)g.file_size / 1024.0 / 1024.0 / 1024.0);
    puts("\nmetadata:");
    for (size_t i = 0; i < g.n_kv; i++) {
        const G4GgufKV *kv = &g.kv[i];
        printf("  %-52s %-7s", kv->key, kv_type(kv->type));
        if (kv->type == G4_GGUF_STRING) print_string(kv->value.str);
        else if (kv->type == G4_GGUF_U32 || kv->type == G4_GGUF_U64 ||
                 kv->type == G4_GGUF_U16 || kv->type == G4_GGUF_U8 ||
                 kv->type == G4_GGUF_BOOL) printf(" %llu", (unsigned long long)kv->value.u64);
        else if (kv->type == G4_GGUF_I32 || kv->type == G4_GGUF_I64 ||
                 kv->type == G4_GGUF_I16 || kv->type == G4_GGUF_I8)
            printf(" %lld", (long long)kv->value.i64);
        else if (kv->type == G4_GGUF_F32 || kv->type == G4_GGUF_F64)
            printf(" %.9g", kv->value.f64);
        else if (kv->type == G4_GGUF_ARRAY)
            printf(" %s[%llu]", kv_type(kv->elem_type), (unsigned long long)kv->count);
        putchar('\n');
    }

    unsigned count[64] = {0};
    uint64_t bytes[64] = {0};
    for (size_t i = 0; i < g.n_tensor; i++) {
        const G4GgufTensor *t = &g.tensor[i];
        if (t->type < 64) { count[t->type]++; bytes[t->type] += t->nbytes; }
        if (show_tensors) {
            printf("  %-60s [", t->name);
            for (uint32_t d = 0; d < t->n_dims; d++)
                printf("%s%llu", d ? "," : "", (unsigned long long)t->dim[d]);
            printf("] %-11s %.3f MiB @ %llu\n", tensor_type(t->type),
                   (double)t->nbytes / 1024.0 / 1024.0,
                   (unsigned long long)(g.data_off + t->rel_off));
        }
    }

    if (show_template) {
        const char *chat_template = NULL;
        if (g4_gguf_get_string(&g, "tokenizer.chat_template", &chat_template)) {
            fputs("\nchat template: MISSING\n", stderr);
            g4_gguf_close(&g);
            return 1;
        }
        printf("\nchat template:\n%s\n", chat_template);
    }
    puts("\ntensor storage:");
    for (unsigned i = 0; i < 64; i++) if (count[i])
        printf("  %-11s %5u tensors %9.3f GiB\n", tensor_type(i), count[i],
               (double)bytes[i] / 1024.0 / 1024.0 / 1024.0);

    G4Config cfg;
    char config_error[192];
    if (!g4_config_load_26b(&g, &cfg, config_error, sizeof config_error)) {
        printf("\nGemma 4 26B-A4B contract: PASS\n");
        printf("  layers %u, hidden %u, experts %u (top %u), vocab %u\n",
               cfg.n_layer, cfg.dim, cfg.n_expert, cfg.n_expert_used, cfg.vocab_size);
        G4ModelIndex model;
        if (!g4_bind_26b(&g, &model, config_error, sizeof config_error)) {
            printf("  tensor binding: PASS\n");
            printf("  resident trunk %.3f GiB + tied embedding %.3f GiB\n",
                   (double)model.resident_bytes / 1024.0 / 1024.0 / 1024.0,
                   (double)model.embedding_bytes / 1024.0 / 1024.0 / 1024.0);
            printf("  expert file %.3f GiB; top-8 reads %.1f MiB/token\n",
                   (double)model.expert_file_bytes / 1024.0 / 1024.0 / 1024.0,
                   (double)model.active_expert_io / 1024.0 / 1024.0);
        } else {
            printf("  tensor binding: FAIL (%s)\n", config_error);
        }
    } else {
        printf("\nGemma 4 26B-A4B contract: FAIL (%s)\n", config_error);
    }

    g4_gguf_close(&g);
    return 0;
}
