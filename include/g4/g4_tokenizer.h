/* SPDX-License-Identifier: Apache-2.0 */
/* Native Gemma 4 SPM-style BPE loaded directly from GGUF metadata. */
#ifndef G4_TOKENIZER_H
#define G4_TOKENIZER_H

#include "g4_gguf.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t *ids;
    size_t count;
    size_t capacity;
} G4TokenList;

typedef struct {
    char **vocab;
    size_t vocab_count;
    int32_t *token_type;
    size_t token_type_count;
    char **merges;
    size_t merge_count;
    uint32_t *vocab_slot; /* id + 1; zero is empty */
    size_t vocab_capacity;
    uint32_t *merge_slot; /* rank + 1; zero is empty */
    size_t merge_capacity;
    uint32_t bos_id, eos_id, unk_id;
} G4Tokenizer;

typedef struct {
    const char *role;
    const char *content;
} G4ChatMessage;

int  g4_tokenizer_init(G4Tokenizer *t, const G4Gguf *g);
void g4_tokenizer_free(G4Tokenizer *t);

void g4_token_list_free(G4TokenList *list);
int  g4_token_list_append(G4TokenList *list, uint32_t id);

int g4_tokenizer_token_id(const G4Tokenizer *t, const char *text, uint32_t *id);

/* Plain text uses Gemma 4's raw UTF-8 BPE: ASCII spaces become U+2581, newlines stay
 * literal, and unknown Unicode pieces fall back to <0xXX> byte tokens. */
int g4_tokenizer_encode_text(const G4Tokenizer *t, const char *text,
                             int add_bos, G4TokenList *out);

/* Canonical text-only single-turn template embedded by Google in the checkpoint.
 * system may be NULL/empty. Exactly one BOS is emitted. */
int g4_tokenizer_encode_chat(const G4Tokenizer *t, const char *prompt,
                             const char *system, G4TokenList *out);
/* Continuation after an assistant <turn|> has already been consumed. */
int g4_tokenizer_encode_chat_turn(const G4Tokenizer *t, const char *prompt,
                                  G4TokenList *out);
/* Stateless OpenAI-style history. Requires an optional first system message followed
 * by alternating user/assistant messages and a final user message. */
int g4_tokenizer_encode_messages(const G4Tokenizer *t,
                                 const G4ChatMessage *messages, size_t count,
                                 G4TokenList *out);

/* Returns one newly allocated byte string. With render_special=0, control and
 * user-defined protocol tokens decode to an empty string. */
int g4_tokenizer_decode_piece(const G4Tokenizer *t, uint32_t id,
                              int render_special, char **text, size_t *length);
int g4_tokenizer_is_eog(const G4Tokenizer *t, uint32_t id);

#endif /* G4_TOKENIZER_H */
