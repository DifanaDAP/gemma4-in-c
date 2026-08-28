/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L

#include "g4_tokenizer.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { G4_TOKEN_NORMAL = 1, G4_TOKEN_CONTROL = 3,
       G4_TOKEN_USER_DEFINED = 4, G4_TOKEN_BYTE = 6 };

typedef struct {
    size_t off, n;
    int prev, next;
} Symbol;

typedef struct {
    int left, right;
    uint32_t rank;
} Bigram;

typedef struct {
    Bigram *item;
    size_t count, capacity;
} BigramHeap;

static uint64_t hash_bytes(uint64_t h, const char *s, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        h ^= (unsigned char)s[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static uint64_t hash_text(const char *s)
{
    return hash_bytes(UINT64_C(1469598103934665603), s, strlen(s));
}

static uint64_t hash_pair(const char *left, size_t nl, const char *right, size_t nr)
{
    uint64_t h = hash_bytes(UINT64_C(1469598103934665603), left, nl);
    const char separator = '\0';
    h = hash_bytes(h, &separator, 1);
    return hash_bytes(h, right, nr);
}

static size_t table_capacity(size_t count)
{
    size_t cap = 16;
    while (cap < count * 2) {
        if (cap > SIZE_MAX / 2) return 0;
        cap *= 2;
    }
    return cap;
}

static int build_vocab_table(G4Tokenizer *t)
{
    t->vocab_capacity = table_capacity(t->vocab_count);
    if (!t->vocab_capacity) return -1;
    t->vocab_slot = (uint32_t *)calloc(t->vocab_capacity, sizeof *t->vocab_slot);
    if (!t->vocab_slot) return -1;
    const size_t mask = t->vocab_capacity - 1;
    for (size_t id = 0; id < t->vocab_count; id++) {
        size_t at = (size_t)hash_text(t->vocab[id]) & mask;
        while (t->vocab_slot[at]) {
            const size_t old = (size_t)t->vocab_slot[at] - 1;
            if (!strcmp(t->vocab[old], t->vocab[id])) break; /* first id wins */
            at = (at + 1) & mask;
        }
        if (!t->vocab_slot[at]) t->vocab_slot[at] = (uint32_t)id + 1;
    }
    return 0;
}

int g4_tokenizer_token_id(const G4Tokenizer *t, const char *text, uint32_t *id)
{
    if (!t || !text || !id || !t->vocab_slot || !t->vocab_capacity) return -1;
    const size_t mask = t->vocab_capacity - 1;
    size_t at = (size_t)hash_text(text) & mask;
    while (t->vocab_slot[at]) {
        const uint32_t found = t->vocab_slot[at] - 1;
        if (!strcmp(t->vocab[found], text)) { *id = found; return 0; }
        at = (at + 1) & mask;
    }
    return -1;
}

static int build_merge_table(G4Tokenizer *t)
{
    t->merge_capacity = table_capacity(t->merge_count);
    if (!t->merge_capacity) return -1;
    t->merge_slot = (uint32_t *)calloc(t->merge_capacity, sizeof *t->merge_slot);
    if (!t->merge_slot) return -1;
    const size_t mask = t->merge_capacity - 1;
    for (size_t rank = 0; rank < t->merge_count; rank++) {
        char *entry = t->merges[rank];
        char *split = strchr(entry + (entry[0] ? 1 : 0), ' ');
        if (!split || !split[1]) return -1;
        *split = '\0';
        const char *right = split + 1;
        size_t at = (size_t)hash_pair(entry, strlen(entry), right, strlen(right)) & mask;
        while (t->merge_slot[at]) at = (at + 1) & mask;
        t->merge_slot[at] = (uint32_t)rank + 1;
    }
    return 0;
}

static int merge_rank(const G4Tokenizer *t, const char *left, size_t nl,
                      const char *right, size_t nr, uint32_t *rank)
{
    const size_t mask = t->merge_capacity - 1;
    size_t at = (size_t)hash_pair(left, nl, right, nr) & mask;
    while (t->merge_slot[at]) {
        const uint32_t r = t->merge_slot[at] - 1;
        const char *a = t->merges[r];
        const char *b = a + strlen(a) + 1;
        if (strlen(a) == nl && strlen(b) == nr &&
            !memcmp(a, left, nl) && !memcmp(b, right, nr)) {
            *rank = r;
            return 0;
        }
        at = (at + 1) & mask;
    }
    return -1;
}

int g4_tokenizer_init(G4Tokenizer *t, const G4Gguf *g)
{
    if (!t || !g) return -1;
    memset(t, 0, sizeof *t);
    const char *model = NULL;
    if (g4_gguf_get_string(g, "tokenizer.ggml.model", &model) || strcmp(model, "gemma4") ||
        g4_gguf_load_string_array(g, "tokenizer.ggml.tokens", &t->vocab,
                                  &t->vocab_count) ||
        g4_gguf_load_i32_array(g, "tokenizer.ggml.token_type", &t->token_type,
                               &t->token_type_count) ||
        g4_gguf_load_string_array(g, "tokenizer.ggml.merges", &t->merges,
                                  &t->merge_count) ||
        g4_gguf_get_u32(g, "tokenizer.ggml.bos_token_id", &t->bos_id) ||
        g4_gguf_get_u32(g, "tokenizer.ggml.eos_token_id", &t->eos_id) ||
        g4_gguf_get_u32(g, "tokenizer.ggml.unknown_token_id", &t->unk_id) ||
        t->vocab_count != t->token_type_count || t->vocab_count > UINT32_MAX ||
        t->merge_count > UINT32_MAX || t->bos_id >= t->vocab_count ||
        t->eos_id >= t->vocab_count || t->unk_id >= t->vocab_count ||
        build_vocab_table(t) || build_merge_table(t)) {
        fputs("g4_tokenizer: invalid or incomplete Gemma 4 tokenizer metadata\n", stderr);
        g4_tokenizer_free(t);
        return -1;
    }
    return 0;
}

void g4_tokenizer_free(G4Tokenizer *t)
{
    if (!t) return;
    g4_gguf_free_string_array(t->vocab, t->vocab_count);
    g4_gguf_free_string_array(t->merges, t->merge_count);
    free(t->token_type);
    free(t->vocab_slot);
    free(t->merge_slot);
    memset(t, 0, sizeof *t);
}

void g4_token_list_free(G4TokenList *list)
{
    if (!list) return;
    free(list->ids);
    memset(list, 0, sizeof *list);
}

int g4_token_list_append(G4TokenList *list, uint32_t id)
{
    if (!list) return -1;
    if (list->count == list->capacity) {
        size_t cap = list->capacity ? list->capacity * 2 : 32;
        if (cap < list->capacity || cap > SIZE_MAX / sizeof *list->ids) return -1;
        uint32_t *grown = (uint32_t *)realloc(list->ids, cap * sizeof *grown);
        if (!grown) return -1;
        list->ids = grown;
        list->capacity = cap;
    }
    list->ids[list->count++] = id;
    return 0;
}

static int bigram_less(Bigram a, Bigram b)
{
    return a.rank < b.rank || (a.rank == b.rank && a.left < b.left);
}

static int heap_push(BigramHeap *h, Bigram value)
{
    if (h->count == h->capacity) {
        size_t cap = h->capacity ? h->capacity * 2 : 32;
        if (cap < h->capacity || cap > SIZE_MAX / sizeof *h->item) return -1;
        Bigram *grown = (Bigram *)realloc(h->item, cap * sizeof *grown);
        if (!grown) return -1;
        h->item = grown;
        h->capacity = cap;
    }
    size_t i = h->count++;
    while (i) {
        const size_t parent = (i - 1) / 2;
        if (!bigram_less(value, h->item[parent])) break;
        h->item[i] = h->item[parent];
        i = parent;
    }
    h->item[i] = value;
    return 0;
}

static Bigram heap_pop(BigramHeap *h)
{
    const Bigram first = h->item[0];
    const Bigram last = h->item[--h->count];
    if (!h->count) return first;
    size_t i = 0;
    while (1) {
        size_t child = i * 2 + 1;
        if (child >= h->count) break;
        if (child + 1 < h->count && bigram_less(h->item[child + 1], h->item[child]))
            child++;
        if (!bigram_less(h->item[child], last)) break;
        h->item[i] = h->item[child];
        i = child;
    }
    h->item[i] = last;
    return first;
}

static int add_bigram(const G4Tokenizer *t, const char *text, Symbol *symbols,
                      int left, int right, BigramHeap *heap)
{
    if (left < 0 || right < 0 || !symbols[left].n || !symbols[right].n) return 0;
    uint32_t rank;
    if (merge_rank(t, text + symbols[left].off, symbols[left].n,
                   text + symbols[right].off, symbols[right].n, &rank)) return 0;
    const Bigram value = {left, right, rank};
    return heap_push(heap, value);
}

static size_t utf8_len(const char *s, size_t remaining)
{
    const unsigned char c = (unsigned char)s[0];
    size_t n = c < 0x80 ? 1 : (c & 0xe0) == 0xc0 ? 2 :
               (c & 0xf0) == 0xe0 ? 3 : (c & 0xf8) == 0xf0 ? 4 : 1;
    if (n > remaining) return 1;
    for (size_t i = 1; i < n; i++)
        if (((unsigned char)s[i] & 0xc0) != 0x80) return 1;
    return n;
}

static int append_fallback_bytes(const G4Tokenizer *t, const char *s, size_t n,
                                 G4TokenList *out)
{
    static const char hex[] = "0123456789ABCDEF";
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        char name[7] = {'<', '0', 'x', hex[c >> 4], hex[c & 15], '>', '\0'};
        uint32_t id = t->unk_id;
        (void)g4_tokenizer_token_id(t, name, &id);
        if (g4_token_list_append(out, id)) return -1;
    }
    return 0;
}

static int encode_segment(const G4Tokenizer *t, const char *text, size_t n,
                          int newline_run, G4TokenList *out)
{
    if (!n) return 0;
    if (newline_run) {
        char *whole = (char *)malloc(n + 1);
        if (!whole) return -1;
        memcpy(whole, text, n); whole[n] = '\0';
        uint32_t id;
        const int found = !g4_tokenizer_token_id(t, whole, &id);
        free(whole);
        if (found) return g4_token_list_append(out, id);
    }

    Symbol *symbols = (Symbol *)calloc(n, sizeof *symbols);
    if (!symbols) return -1;
    size_t count = 0, off = 0;
    while (off < n) {
        const size_t width = utf8_len(text + off, n - off);
        symbols[count].off = off;
        symbols[count].n = width;
        symbols[count].prev = count ? (int)count - 1 : -1;
        symbols[count].next = off + width < n ? (int)count + 1 : -1;
        count++;
        off += width;
    }

    BigramHeap heap = {0};
    int failed = 0;
    for (size_t i = 1; i < count && !failed; i++)
        failed = add_bigram(t, text, symbols, (int)i - 1, (int)i, &heap);
    while (heap.count && !failed) {
        const Bigram b = heap_pop(&heap);
        Symbol *left = &symbols[b.left], *right = &symbols[b.right];
        uint32_t current;
        if (!left->n || !right->n || left->next != b.right ||
            merge_rank(t, text + left->off, left->n,
                       text + right->off, right->n, &current) || current != b.rank)
            continue;
        left->n += right->n;
        left->next = right->next;
        right->n = 0;
        if (right->next >= 0) symbols[right->next].prev = b.left;
        failed = add_bigram(t, text, symbols, left->prev, b.left, &heap) ||
                 add_bigram(t, text, symbols, b.left, left->next, &heap);
    }
    for (size_t i = 0; i < count && !failed; i++) if (symbols[i].n) {
        char *piece = (char *)malloc(symbols[i].n + 1);
        if (!piece) { failed = 1; break; }
        memcpy(piece, text + symbols[i].off, symbols[i].n);
        piece[symbols[i].n] = '\0';
        uint32_t id;
        if (!g4_tokenizer_token_id(t, piece, &id))
            failed = g4_token_list_append(out, id);
        else
            failed = append_fallback_bytes(t, piece, symbols[i].n, out);
        free(piece);
    }
    free(heap.item);
    free(symbols);
    return failed ? -1 : 0;
}

int g4_tokenizer_encode_text(const G4Tokenizer *t, const char *text,
                             int add_bos, G4TokenList *out)
{
    if (!t || !text || !out) return -1;
    if (add_bos && g4_token_list_append(out, t->bos_id)) return -1;
    const size_t input_n = strlen(text);
    if (input_n > (SIZE_MAX - 1) / 3) return -1;
    char *normalized = (char *)malloc(input_n * 3 + 1);
    if (!normalized) return -1;
    size_t n = 0;
    for (size_t i = 0; i < input_n; i++) {
        if (text[i] == ' ') {
            normalized[n++] = (char)0xe2;
            normalized[n++] = (char)0x96;
            normalized[n++] = (char)0x81;
        } else normalized[n++] = text[i];
    }
    normalized[n] = '\0';

    int failed = 0;
    size_t start = 0;
    while (start < n && !failed) {
        const int newline = normalized[start] == '\n';
        size_t end = start + 1;
        while (end < n && (normalized[end] == '\n') == newline) end++;
        failed = encode_segment(t, normalized + start, end - start, newline, out);
        start = end;
    }
    free(normalized);
    return failed ? -1 : 0;
}

static int append_named(const G4Tokenizer *t, const char *name, G4TokenList *out)
{
    uint32_t id;
    if (g4_tokenizer_token_id(t, name, &id)) {
        fprintf(stderr, "g4_tokenizer: required chat token is missing: %s\n", name);
        return -1;
    }
    return g4_token_list_append(out, id);
}

static int encode_trimmed(const G4Tokenizer *t, const char *text, G4TokenList *out)
{
    const unsigned char *begin = (const unsigned char *)text;
    const unsigned char *end = begin + strlen(text);
    while (begin < end && isspace(*begin)) begin++;
    while (end > begin && isspace(end[-1])) end--;
    char *copy = (char *)malloc((size_t)(end - begin) + 1);
    if (!copy) return -1;
    memcpy(copy, begin, (size_t)(end - begin));
    copy[end - begin] = '\0';
    const int rc = g4_tokenizer_encode_text(t, copy, 0, out);
    free(copy);
    return rc;
}

int g4_tokenizer_encode_chat(const G4Tokenizer *t, const char *prompt,
                             const char *system, G4TokenList *out)
{
    G4ChatMessage messages[2];
    size_t count = 0;
    if (system && system[0]) messages[count++] = (G4ChatMessage){"system", system};
    messages[count++] = (G4ChatMessage){"user", prompt};
    return g4_tokenizer_encode_messages(t, messages, count, out);
}

static int append_turn(const G4Tokenizer *t, const char *role, const char *content,
                       G4TokenList *out)
{
    const char *wire_role = !strcmp(role, "assistant") ? "model" : role;
    if (append_named(t, "<|turn>", out) ||
        g4_tokenizer_encode_text(t, wire_role, 0, out) ||
        g4_tokenizer_encode_text(t, "\n", 0, out)) return -1;
    if (!strcmp(role, "assistant") &&
        (append_named(t, "<|channel>", out) ||
         g4_tokenizer_encode_text(t, "thought\n", 0, out) ||
         append_named(t, "<channel|>", out))) return -1;
    return encode_trimmed(t, content, out) || append_named(t, "<turn|>", out) ||
           g4_tokenizer_encode_text(t, "\n", 0, out);
}

static int append_model_prefix(const G4Tokenizer *t, G4TokenList *out)
{
    return append_named(t, "<|turn>", out) ||
           g4_tokenizer_encode_text(t, "model\n", 0, out) ||
           append_named(t, "<|channel>", out) ||
           g4_tokenizer_encode_text(t, "thought\n", 0, out) ||
           append_named(t, "<channel|>", out);
}

int g4_tokenizer_encode_messages(const G4Tokenizer *t,
                                 const G4ChatMessage *messages, size_t count,
                                 G4TokenList *out)
{
    if (!t || !messages || !count || !out ||
        strcmp(messages[count - 1].role, "user") ||
        g4_token_list_append(out, t->bos_id)) return -1;
    size_t at = 0;
    if (!strcmp(messages[0].role, "system")) {
        if (!messages[0].content || append_turn(t, "system", messages[0].content, out))
            return -1;
        at++;
    }
    int want_user = 1;
    for (; at < count; at++) {
        const char *role = messages[at].role;
        const char *content = messages[at].content;
        if (!role || !content || (want_user && strcmp(role, "user")) ||
            (!want_user && strcmp(role, "assistant")) ||
            append_turn(t, role, content, out)) return -1;
        want_user = !want_user;
    }
    return want_user ? -1 : append_model_prefix(t, out);
}

int g4_tokenizer_encode_chat_turn(const G4Tokenizer *t, const char *prompt,
                                  G4TokenList *out)
{
    if (!t || !prompt || !out) return -1;
    return g4_tokenizer_encode_text(t, "\n", 0, out) ||
           append_named(t, "<|turn>", out) ||
           g4_tokenizer_encode_text(t, "user\n", 0, out) ||
           encode_trimmed(t, prompt, out) || append_named(t, "<turn|>", out) ||
           g4_tokenizer_encode_text(t, "\n", 0, out) ||
           append_model_prefix(t, out);
}

static int hex_value(unsigned char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

int g4_tokenizer_decode_piece(const G4Tokenizer *t, uint32_t id,
                              int render_special, char **text, size_t *length)
{
    if (!t || !text || !length || id >= t->vocab_count) return -1;
    const char *piece = t->vocab[id];
    const int32_t type = t->token_type[id];
    if (!render_special && (type == G4_TOKEN_CONTROL || type == G4_TOKEN_USER_DEFINED)) {
        *text = (char *)calloc(1, 1);
        if (!*text) return -1;
        *length = 0;
        return 0;
    }
    if (type == G4_TOKEN_BYTE && strlen(piece) == 6 && !memcmp(piece, "<0x", 3) &&
        piece[5] == '>') {
        const int hi = hex_value((unsigned char)piece[3]);
        const int lo = hex_value((unsigned char)piece[4]);
        if (hi >= 0 && lo >= 0) {
            *text = (char *)malloc(2);
            if (!*text) return -1;
            (*text)[0] = (char)(hi * 16 + lo); (*text)[1] = '\0';
            *length = 1;
            return 0;
        }
    }
    const size_t n = strlen(piece);
    char *decoded = (char *)malloc(n + 1);
    if (!decoded) return -1;
    size_t at = 0;
    for (size_t i = 0; i < n;) {
        if (i + 3 <= n && !memcmp(piece + i, "\xe2\x96\x81", 3)) {
            decoded[at++] = ' ';
            i += 3;
        } else decoded[at++] = piece[i++];
    }
    decoded[at] = '\0';
    *text = decoded;
    *length = at;
    return 0;
}

int g4_tokenizer_is_eog(const G4Tokenizer *t, uint32_t id)
{
    if (!t || id >= t->vocab_count) return 0;
    const char *s = t->vocab[id];
    return id == t->eos_id || !strcmp(s, "<turn|>") || !strcmp(s, "<eos>") ||
           !strcmp(s, "<end_of_turn>");
}
