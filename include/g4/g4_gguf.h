/* SPDX-License-Identifier: Apache-2.0 */
/* g4_gguf.h - bounded, dependency-free GGUF v2/v3 index for Gemma 4 weights.
 *
 * The reader indexes metadata and tensor locations without mapping or loading tensor
 * data. That property is required by the low-memory design: a 14.4 GB checkpoint must
 * remain a file, and callers explicitly pread only the trunk or experts they need.
 */
#ifndef G4_GGUF_H
#define G4_GGUF_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    G4_GGUF_U8 = 0, G4_GGUF_I8, G4_GGUF_U16, G4_GGUF_I16,
    G4_GGUF_U32, G4_GGUF_I32, G4_GGUF_F32, G4_GGUF_BOOL,
    G4_GGUF_STRING, G4_GGUF_ARRAY, G4_GGUF_U64, G4_GGUF_I64,
    G4_GGUF_F64
} G4GgufType;

/* Values are the stable GGML tensor type ids written into GGUF files. */
typedef enum {
    G4_GGML_F32 = 0,
    G4_GGML_F16 = 1,
    G4_GGML_Q4_0 = 2,
    G4_GGML_Q8_0 = 8,
    G4_GGML_Q2_K = 10,
    G4_GGML_Q3_K = 11,
    G4_GGML_Q4_K = 12,
    G4_GGML_Q5_K = 13,
    G4_GGML_Q6_K = 14,
    G4_GGML_Q8_K = 15,
    G4_GGML_I8 = 24,
    G4_GGML_I16 = 25,
    G4_GGML_I32 = 26,
    G4_GGML_I64 = 27,
    G4_GGML_F64 = 28,
    G4_GGML_BF16 = 30
} G4GgmlType;

typedef struct {
    char    *key;
    uint32_t type;       /* G4_GGUF_ARRAY for arrays, scalar type otherwise */
    uint32_t elem_type;  /* scalar type, or the array element type */
    uint64_t count;      /* one for scalars */
    uint64_t data_off;   /* absolute offset of the encoded value(s) */
    union {
        uint64_t u64;
        int64_t  i64;
        double   f64;
        char    *str;
    } value;
} G4GgufKV;

#define G4_GGUF_MAX_DIMS 4

typedef struct {
    char    *name;
    uint32_t n_dims;
    uint64_t dim[G4_GGUF_MAX_DIMS]; /* GGML order: dim[0] is elements per row */
    uint32_t type;
    uint64_t rel_off;                /* relative to data_off */
    uint64_t nbytes;
} G4GgufTensor;

typedef struct {
    int       fd;
    uint32_t  version;
    uint32_t  alignment;
    uint64_t  file_size;
    uint64_t  data_off;
    G4GgufKV *kv;
    size_t    n_kv;
    G4GgufTensor *tensor;
    size_t    n_tensor;
} G4Gguf;

int  g4_gguf_open(G4Gguf *g, const char *path);
void g4_gguf_close(G4Gguf *g);

const G4GgufKV     *g4_gguf_find_key(const G4Gguf *g, const char *key);
const G4GgufTensor *g4_gguf_find_tensor(const G4Gguf *g, const char *name);

int g4_gguf_get_u32(const G4Gguf *g, const char *key, uint32_t *out);
int g4_gguf_get_f32(const G4Gguf *g, const char *key, float *out);
int g4_gguf_get_bool(const G4Gguf *g, const char *key, int *out);
int g4_gguf_get_string(const G4Gguf *g, const char *key, const char **out);

/* Numeric metadata arrays remain on disk. These accessors decode one element with
 * bounds and element-type checks, so architecture arrays do not require a second
 * parser or an unbounded allocation. */
int g4_gguf_get_array_i32(const G4Gguf *g, const char *key,
                          uint64_t index, int32_t *out);
int g4_gguf_get_array_f32(const G4Gguf *g, const char *key,
                          uint64_t index, float *out);
int g4_gguf_get_array_bool(const G4Gguf *g, const char *key,
                           uint64_t index, int *out);

/* Bulk numeric metadata load. Token attributes are used for every decoded token, so
 * reading the full compact array once avoids one pread syscall per vocabulary entry. */
int g4_gguf_load_i32_array(const G4Gguf *g, const char *key,
                           int32_t **out, size_t *count);

/* Explicit bulk load for variable-length arrays such as the vocabulary. The GGUF
 * index itself remains lazy; callers own the returned strings and free them here. */
int  g4_gguf_load_string_array(const G4Gguf *g, const char *key,
                               char ***out, size_t *count);
void g4_gguf_free_string_array(char **items, size_t count);

/* Read raw tensor bytes at a tensor-relative offset. Returns bytes read or -1. */
int64_t g4_gguf_read(const G4Gguf *g, const G4GgufTensor *t,
                     uint64_t rel_off, void *buf, size_t nbytes);

/* Size information needed to index official Gemma GGUF checkpoints. A listed type is
 * not automatically an implemented matmul type; execution support is declared by ops. */
uint32_t g4_ggml_block_size(uint32_t type);
uint32_t g4_ggml_type_size(uint32_t type);

#endif /* G4_GGUF_H */
