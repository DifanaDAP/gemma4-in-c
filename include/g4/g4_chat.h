/* SPDX-License-Identifier: Apache-2.0 */
#ifndef G4_CHAT_H
#define G4_CHAT_H

#include "g4_runtime.h"
#include "g4_tokenizer.h"

typedef struct {
    G4Runtime runtime;
    G4Tokenizer tokenizer;
    float *logits;
} G4Chat;

typedef struct {
    char *text;
    uint32_t prompt_tokens;
    uint32_t completion_tokens;
    int stopped_by_eog;
} G4ChatResult;

int  g4_chat_open(G4Chat *chat, const char *model_path, uint32_t context,
                  uint32_t expert_cache_mb, G4Device device);
void g4_chat_close(G4Chat *chat);
void g4_chat_result_free(G4ChatResult *result);

/* Stateless greedy completion. Resident weights and expert cache are retained, while
 * sequence/KV state is reset before every call. */
int g4_chat_complete(G4Chat *chat, const G4ChatMessage *messages, size_t count,
                     uint32_t max_tokens, G4ChatResult *result,
                     char *error, size_t error_size);

#endif /* G4_CHAT_H */
