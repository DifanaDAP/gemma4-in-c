/* SPDX-License-Identifier: Apache-2.0 */
#ifndef G4_BACKEND_H
#define G4_BACKEND_H

#include <stddef.h>

typedef enum {
    G4_DEVICE_AUTO = 0,
    G4_DEVICE_CPU,
    G4_DEVICE_CUDA
} G4Device;

typedef struct {
    G4Device requested;
    G4Device active;
    const char *name;
} G4Backend;

int g4_device_parse(const char *text, G4Device *device);
const char *g4_device_name(G4Device device);

/* Resolve the requested policy. Runtime probing happens after the GGUF is bound:
 * AUTO may fall back to CPU, while an explicit CUDA request must find a GPU. */
int g4_backend_resolve(G4Device requested, G4Backend *backend,
                       char *error, size_t error_size);

#endif /* G4_BACKEND_H */
