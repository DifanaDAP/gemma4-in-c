/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include "g4_gpu.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Minimal OpenCL 1.2 ABI declarations. Keeping these local lets the native engine use
 * a vendor driver without requiring a multi-gigabyte CUDA toolkit or OpenCL SDK. */
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef intptr_t cl_context_properties;
typedef struct _cl_platform_id *cl_platform_id;
typedef struct _cl_device_id *cl_device_id;
typedef struct _cl_context *cl_context;
typedef struct _cl_command_queue *cl_command_queue;
typedef struct _cl_mem *cl_mem;
typedef struct _cl_program *cl_program;
typedef struct _cl_kernel *cl_kernel;
typedef struct _cl_event *cl_event;

#define CL_SUCCESS 0
#define CL_TRUE 1
#define CL_DEVICE_TYPE_GPU ((cl_device_type)1 << 2)
#define CL_MEM_READ_WRITE ((cl_mem_flags)1 << 0)
#define CL_MEM_READ_ONLY ((cl_mem_flags)1 << 2)
#define CL_DEVICE_NAME 0x102b
#define CL_PROGRAM_BUILD_LOG 0x1183

typedef cl_int (*PFN_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (*PFN_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint,
                                     cl_device_id *, cl_uint *);
typedef cl_int (*PFN_clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
typedef cl_context (*PFN_clCreateContext)(const cl_context_properties *, cl_uint,
                                          const cl_device_id *, void *, void *, cl_int *);
typedef cl_command_queue (*PFN_clCreateCommandQueue)(cl_context, cl_device_id,
                                                      cl_command_queue_properties, cl_int *);
typedef cl_program (*PFN_clCreateProgramWithSource)(cl_context, cl_uint,
                                                    const char **, const size_t *, cl_int *);
typedef cl_int (*PFN_clBuildProgram)(cl_program, cl_uint, const cl_device_id *,
                                     const char *, void *, void *);
typedef cl_int (*PFN_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint,
                                            size_t, void *, size_t *);
typedef cl_kernel (*PFN_clCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_mem (*PFN_clCreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
typedef cl_int (*PFN_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint,
                                           size_t, size_t, const void *, cl_uint,
                                           const cl_event *, cl_event *);
typedef cl_int (*PFN_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint,
                                          size_t, size_t, void *, cl_uint,
                                          const cl_event *, cl_event *);
typedef cl_int (*PFN_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int (*PFN_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint,
                                             const size_t *, const size_t *, const size_t *,
                                             cl_uint, const cl_event *, cl_event *);
typedef cl_int (*PFN_clFinish)(cl_command_queue);
typedef cl_int (*PFN_clReleaseMemObject)(cl_mem);
typedef cl_int (*PFN_clReleaseKernel)(cl_kernel);
typedef cl_int (*PFN_clReleaseProgram)(cl_program);
typedef cl_int (*PFN_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int (*PFN_clReleaseContext)(cl_context);

typedef struct {
    PFN_clGetPlatformIDs GetPlatformIDs;
    PFN_clGetDeviceIDs GetDeviceIDs;
    PFN_clGetDeviceInfo GetDeviceInfo;
    PFN_clCreateContext CreateContext;
    PFN_clCreateCommandQueue CreateCommandQueue;
    PFN_clCreateProgramWithSource CreateProgramWithSource;
    PFN_clBuildProgram BuildProgram;
    PFN_clGetProgramBuildInfo GetProgramBuildInfo;
    PFN_clCreateKernel CreateKernel;
    PFN_clCreateBuffer CreateBuffer;
    PFN_clEnqueueWriteBuffer EnqueueWriteBuffer;
    PFN_clEnqueueReadBuffer EnqueueReadBuffer;
    PFN_clSetKernelArg SetKernelArg;
    PFN_clEnqueueNDRangeKernel EnqueueNDRangeKernel;
    PFN_clFinish Finish;
    PFN_clReleaseMemObject ReleaseMemObject;
    PFN_clReleaseKernel ReleaseKernel;
    PFN_clReleaseProgram ReleaseProgram;
    PFN_clReleaseCommandQueue ReleaseCommandQueue;
    PFN_clReleaseContext ReleaseContext;
} G4OpenCL;

struct G4Gpu {
    void *library;
    G4OpenCL cl;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel q4;
    cl_kernel gelu_mul;
    cl_kernel clear;
    cl_kernel mix;
    cl_mem gate_weights, down_weights;
    cl_mem input, gate_output, hidden, expert_output, output;
    cl_mem *cache;
    uint32_t cache_layers, cache_slots;
    uint32_t dim, expert_ff, top_k;
    size_t gate_bytes, down_bytes;
    char name[160];
};

static const char kernels[] =
"static float fp16_to_f32(ushort h) {\n"
"  uint sign = ((uint)h & 0x8000u) << 16;\n"
"  uint exp = ((uint)h >> 10) & 31u;\n"
"  uint mant = (uint)h & 1023u;\n"
"  if (exp == 0u) {\n"
"    if (mant == 0u) return as_float(sign);\n"
"    int shift = 0; while ((mant & 1024u) == 0u) { mant <<= 1; shift++; }\n"
"    mant &= 1023u; exp = (uint)(113 - shift);\n"
"  } else if (exp == 31u) { return as_float(sign | 0x7f800000u | (mant << 13)); }\n"
"  else { exp += 112u; }\n"
"  return as_float(sign | (exp << 23) | (mant << 13));\n"
"}\n"
"__kernel void q4_matvec(__global float *y, __global const float *x,\n"
"                        __global const uchar *w, ulong offset, int in, int out) {\n"
"  int row = (int)get_group_id(0); int lane = (int)get_local_id(0);\n"
"  if (row >= out) return;\n"
"  int blocks = in / 32; float acc = 0.0f;\n"
"  for (int b = lane; b < blocks; b += 64) {\n"
"    ulong at = offset + ((ulong)row * (ulong)blocks + (ulong)b) * 18ul;\n"
"    ushort h = (ushort)w[at] | ((ushort)w[at + 1ul] << 8);\n"
"    float d = fp16_to_f32(h); int xb = b * 32;\n"
"    for (int j = 0; j < 16; j++) {\n"
"      uchar q = w[at + 2ul + (ulong)j];\n"
"      acc += d * (float)((int)(q & 15) - 8) * x[xb + j];\n"
"      acc += d * (float)((int)(q >> 4) - 8) * x[xb + j + 16];\n"
"    }\n"
"  }\n"
"  __local float partial[64]; partial[lane] = acc; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int step = 32; step > 0; step >>= 1) {\n"
"    if (lane < step) partial[lane] += partial[lane + step];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"  }\n"
"  if (lane == 0) y[row] = partial[0];\n"
"}\n"
"__kernel void gelu_product(__global float *y, __global const float *x, int n) {\n"
"  int i = (int)get_global_id(0); if (i >= n) return;\n"
"  float v = x[i]; float g = 0.5f*v*(1.0f+tanh(0.7978845608028654f*(v+0.044715f*v*v*v)));\n"
"  y[i] = g * x[i+n];\n"
"}\n"
"__kernel void clear_output(__global float *y, int n) {\n"
"  int i = (int)get_global_id(0); if (i < n) y[i] = 0.0f;\n"
"}\n"
"__kernel void mix_output(__global float *y, __global const float *x, float scale, int n) {\n"
"  int i = (int)get_global_id(0); if (i < n) y[i] += scale*x[i];\n"
"}\n";

static void set_error(char *error, size_t size, const char *message, cl_int code)
{
    if (!error || !size) return;
    if (code) snprintf(error, size, "%s (OpenCL %d)", message, (int)code);
    else snprintf(error, size, "%s", message);
}

#define LOAD_CL(field, symbol) do { \
    void *address = dlsym(gpu->library, symbol); \
    if (!address) { set_error(error, error_size, "incomplete OpenCL loader", 0); goto fail; } \
    memcpy(&gpu->cl.field, &address, sizeof address); \
} while (0)

static cl_mem make_buffer(G4Gpu *gpu, cl_mem_flags flags, size_t bytes, cl_int *status)
{
    return gpu->cl.CreateBuffer(gpu->context, flags, bytes, NULL, status);
}

int g4_gpu_create(G4Gpu **result, uint32_t dim, uint32_t expert_ff, uint32_t top_k,
                  size_t gate_bytes, size_t down_bytes,
                  char *error, size_t error_size)
{
    if (!result || !dim || !expert_ff || !top_k || !gate_bytes || !down_bytes) return -1;
    *result = NULL;
    G4Gpu *gpu = (G4Gpu *)calloc(1, sizeof *gpu);
    if (!gpu) { set_error(error, error_size, "out of memory", 0); return -1; }
    gpu->dim = dim; gpu->expert_ff = expert_ff; gpu->top_k = top_k;
    gpu->gate_bytes = gate_bytes; gpu->down_bytes = down_bytes;
    gpu->library = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!gpu->library) { set_error(error, error_size, "OpenCL loader is unavailable", 0); goto fail; }
    LOAD_CL(GetPlatformIDs, "clGetPlatformIDs");
    LOAD_CL(GetDeviceIDs, "clGetDeviceIDs");
    LOAD_CL(GetDeviceInfo, "clGetDeviceInfo");
    LOAD_CL(CreateContext, "clCreateContext");
    LOAD_CL(CreateCommandQueue, "clCreateCommandQueue");
    LOAD_CL(CreateProgramWithSource, "clCreateProgramWithSource");
    LOAD_CL(BuildProgram, "clBuildProgram");
    LOAD_CL(GetProgramBuildInfo, "clGetProgramBuildInfo");
    LOAD_CL(CreateKernel, "clCreateKernel");
    LOAD_CL(CreateBuffer, "clCreateBuffer");
    LOAD_CL(EnqueueWriteBuffer, "clEnqueueWriteBuffer");
    LOAD_CL(EnqueueReadBuffer, "clEnqueueReadBuffer");
    LOAD_CL(SetKernelArg, "clSetKernelArg");
    LOAD_CL(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    LOAD_CL(Finish, "clFinish");
    LOAD_CL(ReleaseMemObject, "clReleaseMemObject");
    LOAD_CL(ReleaseKernel, "clReleaseKernel");
    LOAD_CL(ReleaseProgram, "clReleaseProgram");
    LOAD_CL(ReleaseCommandQueue, "clReleaseCommandQueue");
    LOAD_CL(ReleaseContext, "clReleaseContext");

    cl_platform_id platforms[8]; cl_uint nplatform = 0; cl_int status;
    status = gpu->cl.GetPlatformIDs(8, platforms, &nplatform);
    if (status != CL_SUCCESS || !nplatform) {
        set_error(error, error_size, "no OpenCL platform", status); goto fail;
    }
    for (cl_uint i = 0; i < nplatform && !gpu->device; i++) {
        cl_uint ndevice = 0;
        status = gpu->cl.GetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 1,
                                      &gpu->device, &ndevice);
        if (status != CL_SUCCESS || !ndevice) gpu->device = NULL;
    }
    if (!gpu->device) { set_error(error, error_size, "no OpenCL GPU", 0); goto fail; }
    gpu->cl.GetDeviceInfo(gpu->device, CL_DEVICE_NAME, sizeof gpu->name, gpu->name, NULL);
    gpu->name[sizeof gpu->name - 1] = '\0';
    gpu->context = gpu->cl.CreateContext(NULL, 1, &gpu->device, NULL, NULL, &status);
    if (!gpu->context || status != CL_SUCCESS) {
        set_error(error, error_size, "could not create GPU context", status); goto fail;
    }
    gpu->queue = gpu->cl.CreateCommandQueue(gpu->context, gpu->device, 0, &status);
    if (!gpu->queue || status != CL_SUCCESS) {
        set_error(error, error_size, "could not create GPU queue", status); goto fail;
    }
    const char *source = kernels;
    gpu->program = gpu->cl.CreateProgramWithSource(gpu->context, 1, &source, NULL, &status);
    if (!gpu->program || status != CL_SUCCESS) {
        set_error(error, error_size, "could not create GPU program", status); goto fail;
    }
    status = gpu->cl.BuildProgram(gpu->program, 1, &gpu->device, "-cl-std=CL1.2", NULL, NULL);
    if (status != CL_SUCCESS) {
        char log[2048] = {0};
        gpu->cl.GetProgramBuildInfo(gpu->program, gpu->device, CL_PROGRAM_BUILD_LOG,
                                    sizeof log - 1, log, NULL);
        if (error && error_size) snprintf(error, error_size, "GPU kernel build failed: %.1500s", log);
        goto fail;
    }
    gpu->q4 = gpu->cl.CreateKernel(gpu->program, "q4_matvec", &status);
    if (!gpu->q4 || status != CL_SUCCESS) goto kernel_fail;
    gpu->gelu_mul = gpu->cl.CreateKernel(gpu->program, "gelu_product", &status);
    if (!gpu->gelu_mul || status != CL_SUCCESS) goto kernel_fail;
    gpu->clear = gpu->cl.CreateKernel(gpu->program, "clear_output", &status);
    if (!gpu->clear || status != CL_SUCCESS) goto kernel_fail;
    gpu->mix = gpu->cl.CreateKernel(gpu->program, "mix_output", &status);
    if (!gpu->mix || status != CL_SUCCESS) goto kernel_fail;

    gpu->gate_weights = make_buffer(gpu, CL_MEM_READ_ONLY, gate_bytes * top_k, &status);
    if (!gpu->gate_weights || status != CL_SUCCESS) goto buffer_fail;
    gpu->down_weights = make_buffer(gpu, CL_MEM_READ_ONLY, down_bytes * top_k, &status);
    if (!gpu->down_weights || status != CL_SUCCESS) goto buffer_fail;
    gpu->input = make_buffer(gpu, CL_MEM_READ_ONLY, dim * sizeof(float), &status);
    if (!gpu->input || status != CL_SUCCESS) goto buffer_fail;
    gpu->gate_output = make_buffer(gpu, CL_MEM_READ_WRITE, 2u * expert_ff * sizeof(float), &status);
    if (!gpu->gate_output || status != CL_SUCCESS) goto buffer_fail;
    gpu->hidden = make_buffer(gpu, CL_MEM_READ_WRITE, expert_ff * sizeof(float), &status);
    if (!gpu->hidden || status != CL_SUCCESS) goto buffer_fail;
    gpu->expert_output = make_buffer(gpu, CL_MEM_READ_WRITE, dim * sizeof(float), &status);
    if (!gpu->expert_output || status != CL_SUCCESS) goto buffer_fail;
    gpu->output = make_buffer(gpu, CL_MEM_READ_WRITE, dim * sizeof(float), &status);
    if (!gpu->output || status != CL_SUCCESS) goto buffer_fail;

    if (error && error_size) error[0] = '\0';
    *result = gpu;
    return 0;

buffer_fail:
    set_error(error, error_size, "could not allocate GPU buffers", status); goto fail;
kernel_fail:
    set_error(error, error_size, "could not create GPU kernel", status);
fail:
    g4_gpu_destroy(gpu);
    return -1;
}

static int set_arg(G4Gpu *gpu, cl_kernel kernel, cl_uint index,
                   size_t size, const void *value)
{
    return gpu->cl.SetKernelArg(kernel, index, size, value);
}

static int launch_1d(G4Gpu *gpu, cl_kernel kernel, size_t count)
{
    const size_t local = 64;
    const size_t global = (count + local - 1) / local * local;
    return gpu->cl.EnqueueNDRangeKernel(gpu->queue, kernel, 1, NULL,
                                        &global, &local, 0, NULL, NULL);
}

static int launch_q4(G4Gpu *gpu, size_t rows)
{
    const size_t local = 64;
    const size_t global = rows * local;
    return gpu->cl.EnqueueNDRangeKernel(gpu->queue, gpu->q4, 1, NULL,
                                        &global, &local, 0, NULL, NULL);
}

int g4_gpu_run_experts(G4Gpu *gpu, float *output, const float *input,
                       const void *packed_gate, const void *packed_down,
                       const float *mix, char *error, size_t error_size)
{
    if (!gpu || !output || !input || !packed_gate || !packed_down || !mix) return -1;
    cl_int status = gpu->cl.EnqueueWriteBuffer(gpu->queue, gpu->gate_weights, 0, 0,
                                               gpu->gate_bytes * gpu->top_k,
                                               packed_gate, 0, NULL, NULL);
    if (status == CL_SUCCESS)
        status = gpu->cl.EnqueueWriteBuffer(gpu->queue, gpu->down_weights, 0, 0,
                                            gpu->down_bytes * gpu->top_k,
                                            packed_down, 0, NULL, NULL);
    if (status == CL_SUCCESS)
        status = gpu->cl.EnqueueWriteBuffer(gpu->queue, gpu->input, 0, 0,
                                            gpu->dim * sizeof(float), input, 0, NULL, NULL);
    cl_int dim = (cl_int)gpu->dim;
    if (status == CL_SUCCESS) status = set_arg(gpu, gpu->clear, 0, sizeof gpu->output, &gpu->output);
    if (status == CL_SUCCESS) status = set_arg(gpu, gpu->clear, 1, sizeof dim, &dim);
    if (status == CL_SUCCESS) status = launch_1d(gpu, gpu->clear, gpu->dim);

    for (uint32_t e = 0; e < gpu->top_k && status == CL_SUCCESS; e++) {
        cl_ulong gate_offset = (cl_ulong)e * gpu->gate_bytes;
        cl_int gate_in = (cl_int)gpu->dim, gate_out = (cl_int)(2u * gpu->expert_ff);
        status = set_arg(gpu, gpu->q4, 0, sizeof gpu->gate_output, &gpu->gate_output);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 1, sizeof gpu->input, &gpu->input);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 2, sizeof gpu->gate_weights, &gpu->gate_weights);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 3, sizeof gate_offset, &gate_offset);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 4, sizeof gate_in, &gate_in);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 5, sizeof gate_out, &gate_out);
        if (status == CL_SUCCESS) status = launch_q4(gpu, 2u * gpu->expert_ff);

        cl_int ff = (cl_int)gpu->expert_ff;
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->gelu_mul, 0, sizeof gpu->hidden, &gpu->hidden);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->gelu_mul, 1, sizeof gpu->gate_output, &gpu->gate_output);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->gelu_mul, 2, sizeof ff, &ff);
        if (status == CL_SUCCESS) status = launch_1d(gpu, gpu->gelu_mul, gpu->expert_ff);

        cl_ulong down_offset = (cl_ulong)e * gpu->down_bytes;
        cl_int down_in = (cl_int)gpu->expert_ff, down_out = (cl_int)gpu->dim;
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 0, sizeof gpu->expert_output, &gpu->expert_output);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 1, sizeof gpu->hidden, &gpu->hidden);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 2, sizeof gpu->down_weights, &gpu->down_weights);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 3, sizeof down_offset, &down_offset);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 4, sizeof down_in, &down_in);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 5, sizeof down_out, &down_out);
        if (status == CL_SUCCESS) status = launch_q4(gpu, gpu->dim);

        const float scale = mix[e];
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->mix, 0, sizeof gpu->output, &gpu->output);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->mix, 1, sizeof gpu->expert_output, &gpu->expert_output);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->mix, 2, sizeof scale, &scale);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->mix, 3, sizeof dim, &dim);
        if (status == CL_SUCCESS) status = launch_1d(gpu, gpu->mix, gpu->dim);
    }
    if (status == CL_SUCCESS)
        status = gpu->cl.EnqueueReadBuffer(gpu->queue, gpu->output, CL_TRUE, 0,
                                           gpu->dim * sizeof(float), output, 0, NULL, NULL);
    if (status != CL_SUCCESS) {
        set_error(error, error_size, "GPU expert execution failed", status);
        return -1;
    }
    if (error && error_size) error[0] = '\0';
    return 0;
}

int g4_gpu_cache_configure(G4Gpu *gpu, uint32_t layers, uint64_t budget_bytes,
                           uint32_t *slots_per_layer, size_t *allocated_bytes,
                           char *error, size_t error_size)
{
    if (!gpu || !slots_per_layer || !allocated_bytes) return -1;
    if (gpu->cache) {
        for (uint32_t i = 0; i < gpu->cache_layers; i++)
            if (gpu->cache[i]) gpu->cl.ReleaseMemObject(gpu->cache[i]);
        free(gpu->cache);
        gpu->cache = NULL;
    }
    gpu->cache_layers = gpu->cache_slots = 0;
    *slots_per_layer = 0; *allocated_bytes = 0;
    if (!budget_bytes || !layers) return 0;
    const size_t stride = gpu->gate_bytes + gpu->down_bytes;
    const uint64_t slots = budget_bytes / stride / layers;
    if (!slots || slots > UINT32_MAX) {
        set_error(error, error_size, "GPU cache budget is too small", 0);
        return -1;
    }
    gpu->cache = (cl_mem *)calloc(layers, sizeof *gpu->cache);
    if (!gpu->cache) { set_error(error, error_size, "out of memory", 0); return -1; }
    cl_int status = CL_SUCCESS;
    const size_t layer_bytes = (size_t)slots * stride;
    for (uint32_t i = 0; i < layers; i++) {
        gpu->cache[i] = make_buffer(gpu, CL_MEM_READ_ONLY, layer_bytes, &status);
        if (!gpu->cache[i] || status != CL_SUCCESS) {
            set_error(error, error_size, "could not allocate VRAM expert cache", status);
            for (uint32_t j = 0; j <= i; j++)
                if (gpu->cache[j]) gpu->cl.ReleaseMemObject(gpu->cache[j]);
            free(gpu->cache); gpu->cache = NULL;
            return -1;
        }
    }
    gpu->cache_layers = layers;
    gpu->cache_slots = (uint32_t)slots;
    *slots_per_layer = (uint32_t)slots;
    *allocated_bytes = layer_bytes * layers;
    if (error && error_size) error[0] = '\0';
    return 0;
}

int g4_gpu_cache_store(G4Gpu *gpu, uint32_t layer, uint32_t slot,
                       const void *gate, const void *down,
                       char *error, size_t error_size)
{
    if (!gpu || !gpu->cache || layer >= gpu->cache_layers ||
        slot >= gpu->cache_slots || !gate || !down) return -1;
    const size_t offset = (size_t)slot * (gpu->gate_bytes + gpu->down_bytes);
    cl_int status = gpu->cl.EnqueueWriteBuffer(gpu->queue, gpu->cache[layer], 0,
                                               offset, gpu->gate_bytes, gate,
                                               0, NULL, NULL);
    if (status == CL_SUCCESS)
        status = gpu->cl.EnqueueWriteBuffer(gpu->queue, gpu->cache[layer], 0,
                                            offset + gpu->gate_bytes, gpu->down_bytes,
                                            down, 0, NULL, NULL);
    if (status != CL_SUCCESS) {
        set_error(error, error_size, "could not upload expert to VRAM cache", status);
        return -1;
    }
    return 0;
}

static int run_cached(G4Gpu *gpu, uint32_t layer, const uint32_t *slots,
                      float *output, const float *input, const float *mix)
{
    cl_int status = gpu->cl.EnqueueWriteBuffer(gpu->queue, gpu->input, 0, 0,
                                               gpu->dim * sizeof(float), input,
                                               0, NULL, NULL);
    cl_int dim = (cl_int)gpu->dim;
    if (status == CL_SUCCESS) status = set_arg(gpu, gpu->clear, 0, sizeof gpu->output, &gpu->output);
    if (status == CL_SUCCESS) status = set_arg(gpu, gpu->clear, 1, sizeof dim, &dim);
    if (status == CL_SUCCESS) status = launch_1d(gpu, gpu->clear, gpu->dim);
    const size_t stride = gpu->gate_bytes + gpu->down_bytes;
    for (uint32_t e = 0; e < gpu->top_k && status == CL_SUCCESS; e++) {
        cl_ulong gate_offset = (cl_ulong)slots[e] * stride;
        cl_int gate_in = (cl_int)gpu->dim, gate_out = (cl_int)(2u * gpu->expert_ff);
        status = set_arg(gpu, gpu->q4, 0, sizeof gpu->gate_output, &gpu->gate_output);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 1, sizeof gpu->input, &gpu->input);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 2, sizeof gpu->cache[layer], &gpu->cache[layer]);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 3, sizeof gate_offset, &gate_offset);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 4, sizeof gate_in, &gate_in);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 5, sizeof gate_out, &gate_out);
        if (status == CL_SUCCESS) status = launch_q4(gpu, 2u * gpu->expert_ff);
        cl_int ff = (cl_int)gpu->expert_ff;
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->gelu_mul, 0, sizeof gpu->hidden, &gpu->hidden);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->gelu_mul, 1, sizeof gpu->gate_output, &gpu->gate_output);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->gelu_mul, 2, sizeof ff, &ff);
        if (status == CL_SUCCESS) status = launch_1d(gpu, gpu->gelu_mul, gpu->expert_ff);
        cl_ulong down_offset = gate_offset + gpu->gate_bytes;
        cl_int down_in = (cl_int)gpu->expert_ff, down_out = (cl_int)gpu->dim;
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 0, sizeof gpu->expert_output, &gpu->expert_output);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 1, sizeof gpu->hidden, &gpu->hidden);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 2, sizeof gpu->cache[layer], &gpu->cache[layer]);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 3, sizeof down_offset, &down_offset);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 4, sizeof down_in, &down_in);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->q4, 5, sizeof down_out, &down_out);
        if (status == CL_SUCCESS) status = launch_q4(gpu, gpu->dim);
        const float scale = mix[e];
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->mix, 0, sizeof gpu->output, &gpu->output);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->mix, 1, sizeof gpu->expert_output, &gpu->expert_output);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->mix, 2, sizeof scale, &scale);
        if (status == CL_SUCCESS) status = set_arg(gpu, gpu->mix, 3, sizeof dim, &dim);
        if (status == CL_SUCCESS) status = launch_1d(gpu, gpu->mix, gpu->dim);
    }
    if (status == CL_SUCCESS)
        status = gpu->cl.EnqueueReadBuffer(gpu->queue, gpu->output, CL_TRUE, 0,
                                           gpu->dim * sizeof(float), output, 0, NULL, NULL);
    return status;
}

int g4_gpu_run_cached_experts(G4Gpu *gpu, uint32_t layer, const uint32_t *slots,
                              float *output, const float *input, const float *mix,
                              char *error, size_t error_size)
{
    if (!gpu || !gpu->cache || layer >= gpu->cache_layers || !slots || !output ||
        !input || !mix) return -1;
    const cl_int status = run_cached(gpu, layer, slots, output, input, mix);
    if (status != CL_SUCCESS) {
        set_error(error, error_size, "cached GPU expert execution failed", status);
        return -1;
    }
    if (error && error_size) error[0] = '\0';
    return 0;
}

const char *g4_gpu_name(const G4Gpu *gpu)
{
    return gpu && gpu->name[0] ? gpu->name : "OpenCL GPU";
}

void g4_gpu_destroy(G4Gpu *gpu)
{
    if (!gpu) return;
    if (gpu->cl.Finish && gpu->queue) gpu->cl.Finish(gpu->queue);
    if (gpu->cl.ReleaseMemObject) {
        if (gpu->cache) {
            for (uint32_t i = 0; i < gpu->cache_layers; i++)
                if (gpu->cache[i]) gpu->cl.ReleaseMemObject(gpu->cache[i]);
        }
        if (gpu->output) gpu->cl.ReleaseMemObject(gpu->output);
        if (gpu->expert_output) gpu->cl.ReleaseMemObject(gpu->expert_output);
        if (gpu->hidden) gpu->cl.ReleaseMemObject(gpu->hidden);
        if (gpu->gate_output) gpu->cl.ReleaseMemObject(gpu->gate_output);
        if (gpu->input) gpu->cl.ReleaseMemObject(gpu->input);
        if (gpu->down_weights) gpu->cl.ReleaseMemObject(gpu->down_weights);
        if (gpu->gate_weights) gpu->cl.ReleaseMemObject(gpu->gate_weights);
    }
    if (gpu->cl.ReleaseKernel) {
        if (gpu->mix) gpu->cl.ReleaseKernel(gpu->mix);
        if (gpu->clear) gpu->cl.ReleaseKernel(gpu->clear);
        if (gpu->gelu_mul) gpu->cl.ReleaseKernel(gpu->gelu_mul);
        if (gpu->q4) gpu->cl.ReleaseKernel(gpu->q4);
    }
    if (gpu->cl.ReleaseProgram && gpu->program) gpu->cl.ReleaseProgram(gpu->program);
    if (gpu->cl.ReleaseCommandQueue && gpu->queue) gpu->cl.ReleaseCommandQueue(gpu->queue);
    if (gpu->cl.ReleaseContext && gpu->context) gpu->cl.ReleaseContext(gpu->context);
    if (gpu->library) dlclose(gpu->library);
    free(gpu->cache);
    free(gpu);
}
