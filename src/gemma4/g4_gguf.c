/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L

#include "g4_gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    int fd;
    uint64_t off;
    uint64_t size;
} Cursor;

static int read_at(Cursor *c, void *dst, size_t n)
{
    if ((uint64_t)n > c->size - c->off) return -1;
    size_t done = 0;
    while (done < n) {
        ssize_t got = pread(c->fd, (unsigned char *)dst + done, n - done,
                            (off_t)(c->off + done));
        if (got <= 0) return -1;
        done += (size_t)got;
    }
    c->off += n;
    return 0;
}

static int skip(Cursor *c, uint64_t n)
{
    if (n > c->size - c->off) return -1;
    c->off += n;
    return 0;
}

static int u8(Cursor *c, uint8_t *v) { return read_at(c, v, 1); }

static int u16(Cursor *c, uint16_t *v)
{
    uint8_t b[2];
    if (read_at(c, b, sizeof b)) return -1;
    *v = (uint16_t)b[0] | (uint16_t)b[1] << 8;
    return 0;
}

static int u32(Cursor *c, uint32_t *v)
{
    uint8_t b[4];
    if (read_at(c, b, sizeof b)) return -1;
    *v = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 |
         (uint32_t)b[3] << 24;
    return 0;
}

static int u64(Cursor *c, uint64_t *v)
{
    uint8_t b[8];
    if (read_at(c, b, sizeof b)) return -1;
    *v = 0;
    for (int i = 7; i >= 0; i--) *v = (*v << 8) | b[i];
    return 0;
}

static int string_(Cursor *c, char **out)
{
    uint64_t n;
    if (u64(c, &n) || n > SIZE_MAX - 1 || n > c->size - c->off) return -1;
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) return -1;
    if (read_at(c, s, (size_t)n)) { free(s); return -1; }
    s[n] = '\0';
    *out = s;
    return 0;
}

static size_t scalar_size(uint32_t type)
{
    switch (type) {
    case G4_GGUF_U8: case G4_GGUF_I8: case G4_GGUF_BOOL: return 1;
    case G4_GGUF_U16: case G4_GGUF_I16: return 2;
    case G4_GGUF_U32: case G4_GGUF_I32: case G4_GGUF_F32: return 4;
    case G4_GGUF_U64: case G4_GGUF_I64: case G4_GGUF_F64: return 8;
    default: return 0;
    }
}

static int skip_values(Cursor *c, uint32_t type, uint64_t count)
{
    if (type == G4_GGUF_STRING) {
        for (uint64_t i = 0; i < count; i++) {
            uint64_t n;
            if (u64(c, &n) || skip(c, n)) return -1;
        }
        return 0;
    }
    size_t one = scalar_size(type);
    if (!one || count > UINT64_MAX / one) return -1;
    return skip(c, count * one);
}

static int read_scalar(Cursor *c, G4GgufKV *kv)
{
    kv->data_off = c->off;
    switch (kv->type) {
    case G4_GGUF_U8: case G4_GGUF_BOOL: {
        uint8_t v; if (u8(c, &v)) return -1; kv->value.u64 = v; return 0;
    }
    case G4_GGUF_I8: {
        uint8_t v; if (u8(c, &v)) return -1; kv->value.i64 = (int8_t)v; return 0;
    }
    case G4_GGUF_U16: {
        uint16_t v; if (u16(c, &v)) return -1; kv->value.u64 = v; return 0;
    }
    case G4_GGUF_I16: {
        uint16_t v; if (u16(c, &v)) return -1; kv->value.i64 = (int16_t)v; return 0;
    }
    case G4_GGUF_U32: case G4_GGUF_F32: {
        uint32_t v; if (u32(c, &v)) return -1;
        if (kv->type == G4_GGUF_F32) {
            float f; memcpy(&f, &v, sizeof f); kv->value.f64 = f;
        } else kv->value.u64 = v;
        return 0;
    }
    case G4_GGUF_I32: {
        uint32_t v; if (u32(c, &v)) return -1; kv->value.i64 = (int32_t)v; return 0;
    }
    case G4_GGUF_U64: case G4_GGUF_F64: {
        uint64_t v; if (u64(c, &v)) return -1;
        if (kv->type == G4_GGUF_F64) memcpy(&kv->value.f64, &v, sizeof v);
        else kv->value.u64 = v;
        return 0;
    }
    case G4_GGUF_I64: {
        uint64_t v; if (u64(c, &v)) return -1; kv->value.i64 = (int64_t)v; return 0;
    }
    case G4_GGUF_STRING:
        return string_(c, &kv->value.str);
    default:
        return -1;
    }
}

uint32_t g4_ggml_block_size(uint32_t type)
{
    switch (type) {
    case G4_GGML_Q4_0: case G4_GGML_Q8_0: return 32;
    case G4_GGML_Q2_K: case G4_GGML_Q3_K: case G4_GGML_Q4_K:
    case G4_GGML_Q5_K: case G4_GGML_Q6_K: case G4_GGML_Q8_K: return 256;
    case G4_GGML_F32: case G4_GGML_F16: case G4_GGML_I8:
    case G4_GGML_I16: case G4_GGML_I32: case G4_GGML_I64:
    case G4_GGML_F64: case G4_GGML_BF16: return 1;
    default: return 0;
    }
}

uint32_t g4_ggml_type_size(uint32_t type)
{
    switch (type) {
    case G4_GGML_F32: case G4_GGML_I32: return 4;
    case G4_GGML_F16: case G4_GGML_I16: case G4_GGML_BF16: return 2;
    case G4_GGML_Q4_0: return 18;
    case G4_GGML_Q8_0: return 34;
    case G4_GGML_Q2_K: return 84;
    case G4_GGML_Q3_K: return 110;
    case G4_GGML_Q4_K: return 144;
    case G4_GGML_Q5_K: return 176;
    case G4_GGML_Q6_K: return 210;
    case G4_GGML_Q8_K: return 292;
    case G4_GGML_I8: return 1;
    case G4_GGML_I64: case G4_GGML_F64: return 8;
    default: return 0;
    }
}

static int tensor_size(G4GgufTensor *t)
{
    uint32_t block = g4_ggml_block_size(t->type);
    uint32_t bytes = g4_ggml_type_size(t->type);
    if (!block || !bytes) {
        fprintf(stderr, "g4_gguf: tensor %s uses unsupported GGML type %u\n",
                t->name ? t->name : "?", t->type);
        return -1;
    }
    if (!t->n_dims || t->dim[0] % block) {
        fprintf(stderr, "g4_gguf: tensor %s has row %llu incompatible with block %u\n",
                t->name ? t->name : "?", (unsigned long long)t->dim[0], block);
        return -1;
    }
    uint64_t n = 1;
    for (uint32_t i = 0; i < t->n_dims; i++) {
        if (!t->dim[i] || n > UINT64_MAX / t->dim[i]) return -1;
        n *= t->dim[i];
    }
    if (n / block > UINT64_MAX / bytes) return -1;
    t->nbytes = n / block * bytes;
    return 0;
}

const G4GgufKV *g4_gguf_find_key(const G4Gguf *g, const char *key)
{
    for (size_t i = 0; i < g->n_kv; i++)
        if (!strcmp(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}

const G4GgufTensor *g4_gguf_find_tensor(const G4Gguf *g, const char *name)
{
    for (size_t i = 0; i < g->n_tensor; i++)
        if (!strcmp(g->tensor[i].name, name)) return &g->tensor[i];
    return NULL;
}

int g4_gguf_get_u32(const G4Gguf *g, const char *key, uint32_t *out)
{
    const G4GgufKV *kv = g4_gguf_find_key(g, key);
    if (!kv || kv->type != G4_GGUF_U32 || kv->value.u64 > UINT32_MAX) return -1;
    *out = (uint32_t)kv->value.u64;
    return 0;
}

int g4_gguf_get_f32(const G4Gguf *g, const char *key, float *out)
{
    const G4GgufKV *kv = g4_gguf_find_key(g, key);
    if (!kv || kv->type != G4_GGUF_F32) return -1;
    *out = (float)kv->value.f64;
    return 0;
}

int g4_gguf_get_bool(const G4Gguf *g, const char *key, int *out)
{
    const G4GgufKV *kv = g4_gguf_find_key(g, key);
    if (!kv || kv->type != G4_GGUF_BOOL) return -1;
    *out = kv->value.u64 != 0;
    return 0;
}

int g4_gguf_get_string(const G4Gguf *g, const char *key, const char **out)
{
    const G4GgufKV *kv = g4_gguf_find_key(g, key);
    if (!kv || kv->type != G4_GGUF_STRING) return -1;
    *out = kv->value.str;
    return 0;
}

static int array_read(const G4Gguf *g, const char *key, uint32_t elem_type,
                      uint64_t index, void *buf, size_t nbytes)
{
    const G4GgufKV *kv = g4_gguf_find_key(g, key);
    if (!g || g->fd < 0 || !kv || kv->type != G4_GGUF_ARRAY ||
        kv->elem_type != elem_type || index >= kv->count ||
        index > (UINT64_MAX - kv->data_off) / nbytes) return -1;
    const uint64_t off = kv->data_off + index * nbytes;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t got = pread(g->fd, (unsigned char *)buf + done, nbytes - done,
                            (off_t)(off + done));
        if (got <= 0) return -1;
        done += (size_t)got;
    }
    return 0;
}

int g4_gguf_get_array_i32(const G4Gguf *g, const char *key,
                          uint64_t index, int32_t *out)
{
    uint8_t b[4];
    if (!out || array_read(g, key, G4_GGUF_I32, index, b, sizeof b)) return -1;
    uint32_t v = (uint32_t)b[0] | (uint32_t)b[1] << 8 |
                 (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    *out = (int32_t)v;
    return 0;
}

int g4_gguf_get_array_f32(const G4Gguf *g, const char *key,
                          uint64_t index, float *out)
{
    uint8_t b[4];
    if (!out || array_read(g, key, G4_GGUF_F32, index, b, sizeof b)) return -1;
    uint32_t v = (uint32_t)b[0] | (uint32_t)b[1] << 8 |
                 (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    memcpy(out, &v, sizeof v);
    return 0;
}

int g4_gguf_get_array_bool(const G4Gguf *g, const char *key,
                           uint64_t index, int *out)
{
    uint8_t v;
    if (!out || array_read(g, key, G4_GGUF_BOOL, index, &v, sizeof v) || v > 1)
        return -1;
    *out = v != 0;
    return 0;
}

int g4_gguf_load_i32_array(const G4Gguf *g, const char *key,
                           int32_t **out, size_t *count)
{
    if (!g || g->fd < 0 || !out || !count) return -1;
    const G4GgufKV *kv = g4_gguf_find_key(g, key);
    if (!kv || kv->type != G4_GGUF_ARRAY || kv->elem_type != G4_GGUF_I32 ||
        kv->count > SIZE_MAX / sizeof(int32_t)) return -1;
    const size_t n = (size_t)kv->count;
    int32_t *items = (int32_t *)malloc(n * sizeof *items);
    if (n && !items) return -1;
    const size_t nbytes = n * sizeof *items;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t got = pread(g->fd, (unsigned char *)items + done, nbytes - done,
                            (off_t)(kv->data_off + done));
        if (got <= 0) { free(items); return -1; }
        done += (size_t)got;
    }
    unsigned char *raw = (unsigned char *)items;
    for (size_t i = 0; i < n; i++) {
        const unsigned char b0 = raw[4 * i], b1 = raw[4 * i + 1];
        const unsigned char b2 = raw[4 * i + 2], b3 = raw[4 * i + 3];
        const uint32_t v = (uint32_t)b0 | (uint32_t)b1 << 8 |
                           (uint32_t)b2 << 16 | (uint32_t)b3 << 24;
        items[i] = (int32_t)v;
    }
    *out = items;
    *count = n;
    return 0;
}

void g4_gguf_free_string_array(char **items, size_t count)
{
    if (!items) return;
    for (size_t i = 0; i < count; i++) free(items[i]);
    free(items);
}

int g4_gguf_load_string_array(const G4Gguf *g, const char *key,
                              char ***out, size_t *count)
{
    if (!g || g->fd < 0 || !out || !count) return -1;
    const G4GgufKV *kv = g4_gguf_find_key(g, key);
    if (!kv || kv->type != G4_GGUF_ARRAY || kv->elem_type != G4_GGUF_STRING ||
        kv->count > SIZE_MAX) return -1;
    char **items = (char **)calloc((size_t)kv->count, sizeof *items);
    if (kv->count && !items) return -1;
    Cursor c = {g->fd, kv->data_off, g->file_size};
    for (size_t i = 0; i < (size_t)kv->count; i++) {
        if (string_(&c, &items[i])) {
            g4_gguf_free_string_array(items, (size_t)kv->count);
            return -1;
        }
    }
    *out = items;
    *count = (size_t)kv->count;
    return 0;
}

int g4_gguf_open(G4Gguf *g, const char *path)
{
    memset(g, 0, sizeof *g);
    g->fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "g4_gguf: cannot open %s: %s\n", path, strerror(errno)); return -1; }

    struct stat st;
    if (fstat(fd, &st) || st.st_size < 24) goto bad;
    Cursor c = { fd, 0, (uint64_t)st.st_size };
    char magic[4];
    uint64_t nt, nk;
    if (read_at(&c, magic, sizeof magic) || memcmp(magic, "GGUF", 4) ||
        u32(&c, &g->version) || (g->version != 2 && g->version != 3) ||
        u64(&c, &nt) || u64(&c, &nk) || nt > SIZE_MAX || nk > SIZE_MAX ||
        nt > 10000000u || nk > 1000000u) goto bad;

    g->kv = (G4GgufKV *)calloc((size_t)nk, sizeof *g->kv);
    g->tensor = (G4GgufTensor *)calloc((size_t)nt, sizeof *g->tensor);
    if ((nk && !g->kv) || (nt && !g->tensor)) goto bad;
    g->n_kv = (size_t)nk;
    g->n_tensor = (size_t)nt;

    for (size_t i = 0; i < g->n_kv; i++) {
        G4GgufKV *kv = &g->kv[i];
        if (string_(&c, &kv->key) || u32(&c, &kv->type)) goto bad;
        kv->count = 1;
        kv->elem_type = kv->type;
        if (kv->type == G4_GGUF_ARRAY) {
            if (u32(&c, &kv->elem_type) || kv->elem_type == G4_GGUF_ARRAY ||
                u64(&c, &kv->count)) goto bad;
            kv->data_off = c.off;
            if (skip_values(&c, kv->elem_type, kv->count)) goto bad;
        } else if (read_scalar(&c, kv)) goto bad;
    }

    g->alignment = 32;
    const G4GgufKV *align = g4_gguf_find_key(g, "general.alignment");
    if (align) {
        if (align->type != G4_GGUF_U32 || !align->value.u64 ||
            align->value.u64 > UINT32_MAX) goto bad;
        g->alignment = (uint32_t)align->value.u64;
    }
    if (g->alignment & (g->alignment - 1)) goto bad;

    for (size_t i = 0; i < g->n_tensor; i++) {
        G4GgufTensor *t = &g->tensor[i];
        if (string_(&c, &t->name) || u32(&c, &t->n_dims) ||
            !t->n_dims || t->n_dims > G4_GGUF_MAX_DIMS) goto bad;
        for (uint32_t d = 0; d < t->n_dims; d++) if (u64(&c, &t->dim[d])) goto bad;
        if (u32(&c, &t->type) || u64(&c, &t->rel_off) || tensor_size(t)) goto bad;
    }

    if (c.off > UINT64_MAX - (g->alignment - 1)) goto bad;
    g->data_off = (c.off + g->alignment - 1) & ~(uint64_t)(g->alignment - 1);
    g->file_size = c.size;
    for (size_t i = 0; i < g->n_tensor; i++) {
        G4GgufTensor *t = &g->tensor[i];
        if (t->rel_off > g->file_size - g->data_off ||
            t->nbytes > g->file_size - g->data_off - t->rel_off) goto bad;
    }
    g->fd = fd;
    return 0;

bad:
    fprintf(stderr, "g4_gguf: malformed or unsupported GGUF file %s\n", path);
    close(fd);
    g4_gguf_close(g);
    return -1;
}

void g4_gguf_close(G4Gguf *g)
{
    if (!g) return;
    if (g->fd >= 0) close(g->fd);
    for (size_t i = 0; i < g->n_kv; i++) {
        free(g->kv[i].key);
        if (g->kv[i].type == G4_GGUF_STRING) free(g->kv[i].value.str);
    }
    for (size_t i = 0; i < g->n_tensor; i++) free(g->tensor[i].name);
    free(g->kv);
    free(g->tensor);
    memset(g, 0, sizeof *g);
    g->fd = -1;
}

int64_t g4_gguf_read(const G4Gguf *g, const G4GgufTensor *t,
                     uint64_t rel_off, void *buf, size_t nbytes)
{
    if (!g || g->fd < 0 || !t || rel_off > t->nbytes ||
        (uint64_t)nbytes > t->nbytes - rel_off) return -1;
    uint64_t off = g->data_off + t->rel_off + rel_off;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t got = pread(g->fd, (unsigned char *)buf + done, nbytes - done,
                            (off_t)(off + done));
        if (got <= 0) return -1;
        done += (size_t)got;
    }
    return (int64_t)done;
}
