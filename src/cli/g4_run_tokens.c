/* SPDX-License-Identifier: Apache-2.0 */
/* Native low-memory Gemma 4 CLI: canonical text chat and token-ID diagnostics. */
#define _POSIX_C_SOURCE 200809L

#include "g4_runtime.h"
#include "g4_tokenizer.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const char *model;
    const char *prompt;
    const char *token_text;
    const char *system;
    unsigned gen;
    unsigned context;
    unsigned expert_cache_mb;
    G4Device device;
    int raw_prompt;
    int show_ids;
    int profile;
    int interactive;
    int quiet;
} Options;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void usage(void)
{
    fputs(
        "usage:\n"
        "  g4-run MODEL.gguf --interactive [--system TEXT] [--max-tokens N] [--ctx N]\n"
        "  g4-run MODEL.gguf --prompt TEXT [--system TEXT] [--max-tokens N] [--ctx N]\n"
        "  g4-run MODEL.gguf --prompt TEXT --raw-prompt [--max-tokens N] [--ctx N]\n"
        "  g4-run MODEL.gguf --tokens 2,123,... [--max-tokens N] [--ctx N]\n"
        "options:\n"
        "  --gen N            alias for --max-tokens\n"
        "  --show-token-ids   print prompt and generated token IDs to stderr\n"
        "  --profile          report time spent in each runtime phase\n"
        "  --quiet            hide per-token progress (keeps assistant text clean)\n"
        "  --device NAME      auto, cpu, or gpu (cuda/opencl aliases; default: auto)\n"
        "  --expert-cache-mb N|auto  cache budget (default: GPU 3072, CPU 128; 0 disables)\n",
        stderr);
}

static int parse_unsigned(const char *text, unsigned *out)
{
    char *end = NULL;
    errno = 0;
    const unsigned long value = strtoul(text, &end, 10);
    if (errno || end == text || *end || !value || value > UINT32_MAX) return -1;
    *out = (unsigned)value;
    return 0;
}

static int parse_nonnegative(const char *text, unsigned *out)
{
    char *end = NULL;
    errno = 0;
    const unsigned long value = strtoul(text, &end, 10);
    if (errno || end == text || *end || value > UINT32_MAX) return -1;
    *out = (unsigned)value;
    return 0;
}

static int parse_cache(const char *text, unsigned *out)
{
    if (!strcmp(text, "auto")) {
        *out = G4_EXPERT_CACHE_AUTO;
        return 0;
    }
    return parse_nonnegative(text, out);
}

static int parse_options(int argc, char **argv, Options *o)
{
    memset(o, 0, sizeof *o);
    o->gen = 32;
    o->expert_cache_mb = G4_EXPERT_CACHE_AUTO;
    o->device = G4_DEVICE_AUTO;
    if (argc < 3) return -1;
    o->model = argv[1];
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--prompt") && i + 1 < argc) o->prompt = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) o->token_text = argv[++i];
        else if (!strcmp(argv[i], "--system") && i + 1 < argc) o->system = argv[++i];
        else if ((!strcmp(argv[i], "--gen") || !strcmp(argv[i], "--max-tokens")) &&
                 i + 1 < argc) {
            if (parse_unsigned(argv[++i], &o->gen)) return -1;
        } else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) {
            if (parse_unsigned(argv[++i], &o->context)) return -1;
        } else if (!strcmp(argv[i], "--expert-cache-mb") && i + 1 < argc) {
            if (parse_cache(argv[++i], &o->expert_cache_mb)) return -1;
        } else if (!strcmp(argv[i], "--device") && i + 1 < argc) {
            if (g4_device_parse(argv[++i], &o->device)) return -1;
        } else if (!strcmp(argv[i], "--raw-prompt")) o->raw_prompt = 1;
        else if (!strcmp(argv[i], "--show-token-ids")) o->show_ids = 1;
        else if (!strcmp(argv[i], "--profile")) o->profile = 1;
        else if (!strcmp(argv[i], "--interactive")) o->interactive = 1;
        else if (!strcmp(argv[i], "--quiet")) o->quiet = 1;
        else return -1;
    }
    if ((!o->interactive && (!!o->prompt == !!o->token_text)) ||
        (o->interactive && (o->prompt || o->token_text)) ||
        (o->system && !o->prompt && !o->interactive) ||
        (o->raw_prompt && !o->prompt) || (o->raw_prompt && o->system)) return -1;
    return 0;
}

static int parse_tokens(const char *text, G4TokenList *out)
{
    char *copy = strdup(text);
    if (!copy) return -1;
    char *save = NULL;
    int failed = 0;
    for (char *part = strtok_r(copy, ",", &save); part && !failed;
         part = strtok_r(NULL, ",", &save)) {
        char *end = NULL;
        errno = 0;
        const unsigned long value = strtoul(part, &end, 10);
        if (errno || end == part || *end || value > UINT32_MAX ||
            g4_token_list_append(out, (uint32_t)value)) failed = 1;
    }
    free(copy);
    return failed || !out->count ? -1 : 0;
}

static uint32_t argmax(const float *x, uint32_t n)
{
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

static void print_ids(const char *label, const uint32_t *ids, size_t count)
{
    fprintf(stderr, "%s [", label);
    for (size_t i = 0; i < count; i++) fprintf(stderr, "%s%u", i ? ", " : "", ids[i]);
    fputs("]\n", stderr);
}

static int run_interactive(G4Runtime *rt, const Options *options,
                           G4Tokenizer *tokenizer, float *logits)
{
    char *line = NULL;
    size_t capacity = 0;
    int first = 1;
    uint32_t turn_end = 0;
    if (g4_tokenizer_token_id(tokenizer, "<turn|>", &turn_end)) return -1;
    fputs("interactive mode: /exit quit, /clear reset chat, /status context info\n", stderr);
    for (;;) {
        fputs("you> ", stderr);
        fflush(stderr);
        const ssize_t got = getline(&line, &capacity, stdin);
        if (got < 0) break;
        while (*line && (line[strlen(line) - 1] == '\n' ||
                         line[strlen(line) - 1] == '\r'))
            line[strlen(line) - 1] = '\0';
        if (!strcmp(line, "/exit") || !strcmp(line, "/quit")) break;
        if (!strcmp(line, "/clear")) {
            g4_runtime_reset(rt);
            first = 1;
            fputs("g4-run: conversation cleared; model and GPU cache remain loaded\n", stderr);
            continue;
        }
        if (!strcmp(line, "/status")) {
            fprintf(stderr, "g4-run: context %u/%u active tokens; absolute position %llu; "
                            "backend %s; expert cache %.1f MiB\n",
                    g4_runtime_context_used(rt), rt->global_context,
                    (unsigned long long)rt->position, rt->backend.name,
                    (double)rt->expert_cache.bytes / 1024.0 / 1024.0);
            continue;
        }
        if (!line[0]) continue;

        G4TokenList turn = {0};
        const int encoded = first
            ? g4_tokenizer_encode_chat(tokenizer, line, options->system, &turn)
            : g4_tokenizer_encode_chat_turn(tokenizer, line, &turn);
        if (encoded) {
            fputs("g4-run: interactive turn tokenization failed\n", stderr);
            g4_token_list_free(&turn); free(line); return -1;
        }
        if (turn.count + 2 > rt->global_context) {
            fprintf(stderr, "g4-run: this message needs %zu tokens but context is %u\n",
                    turn.count, rt->global_context);
            g4_token_list_free(&turn);
            continue;
        }
        unsigned desired = options->gen;
        const uint64_t maximum_after_prompt = rt->global_context - turn.count - 1;
        if (desired > maximum_after_prompt) desired = (unsigned)maximum_after_prompt;
        const uint32_t used = g4_runtime_context_used(rt);
        const uint32_t keep = rt->global_context - (uint32_t)turn.count - desired - 1;
        if (used > keep) {
            const uint32_t dropped = used - keep;
            if (g4_runtime_trim_context(rt, keep)) {
                g4_token_list_free(&turn); free(line); return -1;
            }
            fprintf(stderr, "g4-run: rolling context dropped %u oldest tokens; "
                            "%u recent tokens retained\n", dropped, keep);
        }
        for (size_t i = 0; i < turn.count; i++) {
            const int failed = i + 1 < turn.count
                ? g4_runtime_consume(rt, turn.ids[i])
                : g4_runtime_step(rt, turn.ids[i], logits);
            if (failed) {
                fputs("g4-run: interactive prompt graph failed\n", stderr);
                g4_token_list_free(&turn); free(line); return -1;
            }
        }
        g4_token_list_free(&turn);
        first = 0;

        const uint32_t active = g4_runtime_context_used(rt);
        unsigned generation_limit = options->gen;
        const uint32_t available = rt->global_context - active;
        if (generation_limit + 1 > available) generation_limit = available - 1;

        fputs("assistant: ", stdout);
        fflush(stdout);
        int closed = 0;
        for (unsigned i = 0; i < generation_limit; i++) {
            const uint32_t next = argmax(logits, rt->model.config.vocab_size);
            if (g4_tokenizer_is_eog(tokenizer, next)) {
                if (g4_runtime_consume(rt, next)) { free(line); return -1; }
                closed = 1;
                break;
            }
            char *piece = NULL;
            size_t n = 0;
            if (g4_tokenizer_decode_piece(tokenizer, next, 0, &piece, &n)) {
                free(line); return -1;
            }
            fwrite(piece, 1, n, stdout);
            fflush(stdout);
            free(piece);
            if (g4_runtime_step(rt, next, logits)) { free(line); return -1; }
        }
        if (!closed) {
            if (g4_runtime_consume(rt, turn_end)) { free(line); return -1; }
            fprintf(stderr, "\ng4-run: response reached --max-tokens %u; "
                            "increase it if the answer is incomplete\n", generation_limit);
        }
        putchar('\n');
        fflush(stdout);
    }
    free(line);
    return 0;
}

int main(int argc, char **argv)
{
    Options options;
    if (parse_options(argc, argv, &options)) { usage(); return 2; }

    G4Tokenizer tokenizer;
    int have_tokenizer = 0;
    G4TokenList prompt = {0};
    if (options.prompt || options.interactive) {
        G4Gguf vocab_gguf;
        if (g4_gguf_open(&vocab_gguf, options.model)) return 1;
        if (g4_tokenizer_init(&tokenizer, &vocab_gguf)) {
            g4_gguf_close(&vocab_gguf);
            return 1;
        }
        have_tokenizer = 1;
        const int failed = options.interactive ? 0 : options.raw_prompt
            ? g4_tokenizer_encode_text(&tokenizer, options.prompt, 1, &prompt)
            : g4_tokenizer_encode_chat(&tokenizer, options.prompt, options.system, &prompt);
        g4_gguf_close(&vocab_gguf);
        if (failed) {
            fputs("g4-run: prompt tokenization failed\n", stderr);
            g4_token_list_free(&prompt); g4_tokenizer_free(&tokenizer); return 1;
        }
    } else if (parse_tokens(options.token_text, &prompt)) {
        fputs("g4-run: invalid token list\n", stderr);
        return 2;
    }

    if (options.show_ids) print_ids("prompt token ids:", prompt.ids, prompt.count);
    const uint64_t needed = prompt.count + options.gen - 1;
    if (!options.context && options.interactive) options.context = 512;
    if (!options.context) options.context = needed < 64 ? 64 :
                                           needed > UINT32_MAX ? 0 : (unsigned)needed;
    if (!options.context || needed > options.context) {
        fprintf(stderr, "g4-run: context %u is smaller than %zu prompt + %u output tokens\n",
                options.context, prompt.count, options.gen);
        g4_token_list_free(&prompt);
        if (have_tokenizer) g4_tokenizer_free(&tokenizer);
        return 2;
    }

    G4Runtime rt;
    fprintf(stderr, "loading native Gemma 4 resident weights (context %u)...\n",
            options.context);
    const double start = now();
    if (g4_runtime_open_device(&rt, options.model, options.context, options.device)) {
        g4_token_list_free(&prompt);
        if (have_tokenizer) g4_tokenizer_free(&tokenizer);
        return 1;
    }
    unsigned cache_mb = options.expert_cache_mb;
    if (cache_mb == G4_EXPERT_CACHE_AUTO)
        cache_mb = rt.backend.active == G4_DEVICE_CUDA ? 3072u : 128u;
    if (g4_runtime_set_expert_cache_mb(&rt, cache_mb) &&
        (options.expert_cache_mb != G4_EXPERT_CACHE_AUTO ||
         (cache_mb = 128u, g4_runtime_set_expert_cache_mb(&rt, cache_mb)))) {
        fprintf(stderr, "g4-run: expert cache budget %u MiB is too small or unavailable\n",
                cache_mb);
        g4_runtime_close(&rt); g4_token_list_free(&prompt);
        if (have_tokenizer) g4_tokenizer_free(&tokenizer);
        return 1;
    }
    g4_runtime_enable_profile(&rt, options.profile);
    fprintf(stderr, "loaded %.3f GiB in %.2f s; backend %s; expert cache %.1f MiB; "
                    "processing %zu prompt tokens\n",
            (double)rt.store.bytes / 1024.0 / 1024.0 / 1024.0,
            now() - start, rt.backend.name,
            (double)rt.expert_cache.bytes / 1024.0 / 1024.0,
            prompt.count);
    for (size_t i = 0; i < prompt.count; i++) {
        if (prompt.ids[i] >= rt.model.config.vocab_size) {
            fprintf(stderr, "g4-run: prompt token %u is outside vocabulary\n", prompt.ids[i]);
            g4_runtime_close(&rt); g4_token_list_free(&prompt);
            if (have_tokenizer) g4_tokenizer_free(&tokenizer);
            return 1;
        }
    }

    float *logits = (float *)calloc(rt.model.config.vocab_size, sizeof *logits);
    uint32_t *generated = (uint32_t *)calloc(options.gen, sizeof *generated);
    if (!logits || !generated) {
        fputs("g4-run: could not allocate logits\n", stderr);
        free(logits); free(generated); g4_runtime_close(&rt); g4_token_list_free(&prompt);
        if (have_tokenizer) g4_tokenizer_free(&tokenizer);
        return 1;
    }

    if (options.interactive) {
        const int failed = run_interactive(&rt, &options, &tokenizer, logits);
        free(logits); free(generated); g4_runtime_close(&rt);
        g4_token_list_free(&prompt); g4_tokenizer_free(&tokenizer);
        return failed ? 1 : 0;
    }

    for (size_t i = 0; i < prompt.count; i++) {
        const double token_start = now();
        const int failed = i + 1 < prompt.count
            ? g4_runtime_consume(&rt, prompt.ids[i])
            : g4_runtime_step(&rt, prompt.ids[i], logits);
        if (failed) {
            fprintf(stderr, "g4-run: graph failed at prompt position %zu\n", i);
            free(logits); free(generated); g4_runtime_close(&rt);
            g4_token_list_free(&prompt);
            if (have_tokenizer) g4_tokenizer_free(&tokenizer);
            return 1;
        }
        if (!options.quiet) {
            fprintf(stderr, "\rprompt %zu/%zu (last %.2f s)", i + 1, prompt.count,
                    now() - token_start);
            fflush(stderr);
        }
    }
    if (!options.quiet) fputc('\n', stderr);

    size_t generated_count = 0;
    int run_failed = 0;
    if (have_tokenizer) fputs("assistant: ", stdout);
    for (unsigned i = 0; i < options.gen; i++) {
        const uint32_t next = argmax(logits, rt.model.config.vocab_size);
        if (have_tokenizer && g4_tokenizer_is_eog(&tokenizer, next)) break;
        generated[generated_count++] = next;
        if (have_tokenizer) {
            char *piece = NULL;
            size_t n = 0;
            if (g4_tokenizer_decode_piece(&tokenizer, next, 0, &piece, &n)) {
                run_failed = 1;
                break;
            }
            fwrite(piece, 1, n, stdout);
            fflush(stdout);
            free(piece);
        }
        if (i + 1 < options.gen) {
            const double token_start = now();
            if (g4_runtime_step(&rt, next, logits)) {
                fputs("\ng4-run: generation graph failed\n", stderr);
                run_failed = 1;
                break;
            }
            if (!options.quiet)
                fprintf(stderr, "generated %u/%u (%.2f s)\n", i + 1, options.gen,
                        now() - token_start);
        }
    }
    if (have_tokenizer) { putchar('\n'); fflush(stdout); }
    if (!have_tokenizer || options.show_ids)
        print_ids("generated token ids:", generated, generated_count);
    if (options.profile && rt.stats.steps) {
        const double total = rt.stats.embedding_seconds + rt.stats.attention_seconds +
                             rt.stats.dense_seconds + rt.stats.routing_seconds +
                             rt.stats.expert_io_seconds + rt.stats.expert_compute_seconds +
                             rt.stats.logits_seconds;
        fprintf(stderr,
                "profile (%llu steps, %.3f s/step):\n"
                "  embedding      %8.3f s  %5.1f%%\n"
                "  attention      %8.3f s  %5.1f%%\n"
                "  dense FFN      %8.3f s  %5.1f%%\n"
                "  routing        %8.3f s  %5.1f%%\n"
                "  expert I/O     %8.3f s  %5.1f%%  (%.3f GiB, %llu hit/%llu miss)\n"
                "  expert compute %8.3f s  %5.1f%%\n"
                "  output logits  %8.3f s  %5.1f%%\n",
                (unsigned long long)rt.stats.steps, total / rt.stats.steps,
                rt.stats.embedding_seconds, 100.0 * rt.stats.embedding_seconds / total,
                rt.stats.attention_seconds, 100.0 * rt.stats.attention_seconds / total,
                rt.stats.dense_seconds, 100.0 * rt.stats.dense_seconds / total,
                rt.stats.routing_seconds, 100.0 * rt.stats.routing_seconds / total,
                rt.stats.expert_io_seconds, 100.0 * rt.stats.expert_io_seconds / total,
                (double)rt.stats.expert_bytes_read / 1024.0 / 1024.0 / 1024.0,
                (unsigned long long)rt.stats.expert_cache_hits,
                (unsigned long long)rt.stats.expert_cache_misses,
                rt.stats.expert_compute_seconds,
                100.0 * rt.stats.expert_compute_seconds / total,
                rt.stats.logits_seconds, 100.0 * rt.stats.logits_seconds / total);
    }

    free(logits);
    free(generated);
    g4_runtime_close(&rt);
    g4_token_list_free(&prompt);
    if (have_tokenizer) g4_tokenizer_free(&tokenizer);
    return run_failed ? 1 : 0;
}
