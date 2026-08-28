/* SPDX-License-Identifier: Apache-2.0 */
#include "g4_chat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_error(char *error, size_t size, const char *message)
{
    if (error && size) snprintf(error, size, "%s", message);
}

static uint32_t argmax(const float *values, uint32_t count)
{
    uint32_t best = 0;
    for (uint32_t i = 1; i < count; i++) if (values[i] > values[best]) best = i;
    return best;
}

static int append_bytes(char **text, size_t *length, size_t *capacity,
                        const char *piece, size_t piece_length)
{
    if (piece_length > SIZE_MAX - *length - 1) return -1;
    const size_t needed = *length + piece_length + 1;
    if (needed > *capacity) {
        size_t next = *capacity ? *capacity : 256;
        while (next < needed) {
            if (next > SIZE_MAX / 2) { next = needed; break; }
            next *= 2;
        }
        char *grown = (char *)realloc(*text, next);
        if (!grown) return -1;
        *text = grown;
        *capacity = next;
    }
    memcpy(*text + *length, piece, piece_length);
    *length += piece_length;
    (*text)[*length] = '\0';
    return 0;
}

int g4_chat_open(G4Chat *chat, const char *model_path, uint32_t context,
                 uint32_t expert_cache_mb, G4Device device)
{
    if (!chat || !model_path || !context) return -1;
    memset(chat, 0, sizeof *chat);
    chat->runtime.gguf.fd = -1;
    if (g4_runtime_open_device(&chat->runtime, model_path, context, device)) {
        g4_chat_close(chat);
        return -1;
    }
    const int automatic_cache = expert_cache_mb == G4_EXPERT_CACHE_AUTO;
    if (automatic_cache)
        expert_cache_mb = chat->runtime.backend.active == G4_DEVICE_CUDA ? 3072u : 128u;
    if ((g4_runtime_set_expert_cache_mb(&chat->runtime, expert_cache_mb) &&
         (!automatic_cache ||
          g4_runtime_set_expert_cache_mb(&chat->runtime, 128u))) ||
        g4_tokenizer_init(&chat->tokenizer, &chat->runtime.gguf)) {
        g4_chat_close(chat);
        return -1;
    }
    chat->logits = (float *)calloc(chat->runtime.model.config.vocab_size,
                                   sizeof *chat->logits);
    if (!chat->logits) {
        g4_chat_close(chat);
        return -1;
    }
    return 0;
}

void g4_chat_close(G4Chat *chat)
{
    if (!chat) return;
    free(chat->logits);
    g4_tokenizer_free(&chat->tokenizer);
    g4_runtime_close(&chat->runtime);
    memset(chat, 0, sizeof *chat);
    chat->runtime.gguf.fd = -1;
}

void g4_chat_result_free(G4ChatResult *result)
{
    if (!result) return;
    free(result->text);
    memset(result, 0, sizeof *result);
}

int g4_chat_complete(G4Chat *chat, const G4ChatMessage *messages, size_t count,
                     uint32_t max_tokens, G4ChatResult *result,
                     char *error, size_t error_size)
{
    if (!chat || !chat->logits || !messages || !count || !max_tokens || !result) {
        set_error(error, error_size, "invalid completion arguments");
        return -1;
    }
    memset(result, 0, sizeof *result);
    G4TokenList prompt = {0};
    if (g4_tokenizer_encode_messages(&chat->tokenizer, messages, count, &prompt)) {
        set_error(error, error_size, "messages must end in user and alternate roles");
        return -1;
    }
    if (prompt.count > UINT32_MAX ||
        prompt.count + (uint64_t)max_tokens - 1 > chat->runtime.global_context) {
        g4_token_list_free(&prompt);
        set_error(error, error_size, "prompt and max_tokens exceed context");
        return -1;
    }

    g4_runtime_reset(&chat->runtime);
    for (size_t i = 0; i < prompt.count; i++) {
        const int failed = i + 1 < prompt.count
            ? g4_runtime_consume(&chat->runtime, prompt.ids[i])
            : g4_runtime_step(&chat->runtime, prompt.ids[i], chat->logits);
        if (failed) {
            g4_token_list_free(&prompt);
            set_error(error, error_size, "prompt inference failed");
            return -1;
        }
    }
    result->prompt_tokens = (uint32_t)prompt.count;
    g4_token_list_free(&prompt);

    size_t length = 0, capacity = 0;
    for (uint32_t i = 0; i < max_tokens; i++) {
        const uint32_t next = argmax(chat->logits, chat->runtime.model.config.vocab_size);
        if (g4_tokenizer_is_eog(&chat->tokenizer, next)) {
            result->stopped_by_eog = 1;
            break;
        }
        char *piece = NULL;
        size_t piece_length = 0;
        if (g4_tokenizer_decode_piece(&chat->tokenizer, next, 0,
                                      &piece, &piece_length) ||
            append_bytes(&result->text, &length, &capacity, piece, piece_length)) {
            free(piece);
            g4_chat_result_free(result);
            set_error(error, error_size, "completion decoding failed");
            return -1;
        }
        free(piece);
        result->completion_tokens++;
        if (i + 1 < max_tokens &&
            g4_runtime_step(&chat->runtime, next, chat->logits)) {
            g4_chat_result_free(result);
            set_error(error, error_size, "completion inference failed");
            return -1;
        }
    }
    if (!result->text) {
        result->text = (char *)calloc(1, 1);
        if (!result->text) {
            set_error(error, error_size, "completion allocation failed");
            return -1;
        }
    }
    if (error && error_size) error[0] = '\0';
    return 0;
}
