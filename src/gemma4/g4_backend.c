/* SPDX-License-Identifier: Apache-2.0 */
#include "g4_backend.h"

#include <stdio.h>
#include <string.h>

int g4_device_parse(const char *text, G4Device *device)
{
    if (!text || !device) return -1;
    if (!strcmp(text, "auto")) *device = G4_DEVICE_AUTO;
    else if (!strcmp(text, "cpu")) *device = G4_DEVICE_CPU;
    else if (!strcmp(text, "gpu") || !strcmp(text, "cuda") || !strcmp(text, "opencl"))
        *device = G4_DEVICE_CUDA;
    else return -1;
    return 0;
}

const char *g4_device_name(G4Device device)
{
    switch (device) {
    case G4_DEVICE_AUTO: return "auto";
    case G4_DEVICE_CPU: return "cpu-avx2";
    case G4_DEVICE_CUDA: return "cuda";
    default: return "unknown";
    }
}

int g4_backend_resolve(G4Device requested, G4Backend *backend,
                       char *error, size_t error_size)
{
    if (!backend) return -1;
    memset(backend, 0, sizeof *backend);
    backend->requested = requested;
    if (requested == G4_DEVICE_AUTO || requested == G4_DEVICE_CPU) {
        backend->active = G4_DEVICE_CPU;
        backend->name = g4_device_name(backend->active);
        if (error && error_size) error[0] = '\0';
        return 0;
    }
    if (requested == G4_DEVICE_CUDA) {
        backend->active = G4_DEVICE_CUDA;
        backend->name = "gpu-opencl";
        if (error && error_size) error[0] = '\0';
        return 0;
    }
    if (error && error_size) snprintf(error, error_size, "unknown backend device");
    return -1;
}
