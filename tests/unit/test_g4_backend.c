/* SPDX-License-Identifier: Apache-2.0 */
#include "g4_backend.h"

#include <stdio.h>
#include <string.h>

int main(void)
{
    int failures = 0;
    G4Device device;
    G4Backend backend;
    char error[128];

    failures += g4_device_parse("auto", &device) || device != G4_DEVICE_AUTO;
    failures += g4_device_parse("cpu", &device) || device != G4_DEVICE_CPU;
    failures += g4_device_parse("cuda", &device) || device != G4_DEVICE_CUDA;
    failures += g4_device_parse("gpu", &device) || device != G4_DEVICE_CUDA;
    failures += g4_device_parse("opencl", &device) || device != G4_DEVICE_CUDA;
    failures += !g4_device_parse("metal", &device);
    failures += g4_backend_resolve(G4_DEVICE_AUTO, &backend, error, sizeof error) ||
                backend.active != G4_DEVICE_CPU || strcmp(backend.name, "cpu-avx2");
    failures += g4_backend_resolve(G4_DEVICE_CPU, &backend, error, sizeof error) ||
                backend.active != G4_DEVICE_CPU;
    failures += g4_backend_resolve(G4_DEVICE_CUDA, &backend, error, sizeof error) ||
                backend.active != G4_DEVICE_CUDA || strcmp(backend.name, "gpu-opencl");

    if (failures) {
        fprintf(stderr, "Gemma 4 backend failures: %d\n", failures);
        return 1;
    }
    puts("GEMMA4 BACKEND SELECTION PASSED");
    return 0;
}
