#ifndef BLAZE_CUDA_COMPILE_STUB_H
#define BLAZE_CUDA_COMPILE_STUB_H

/* Host-only syntax-check declarations for clang --cuda-host-only on a Mac.
 * This file is never used by nvcc or a product build. It deliberately has no
 * implementation: its only job is to let the Darwin gate parse and lower the
 * CUDA translation unit, including every kernel launch and exported C ABI. */
#include <stddef.h>

#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
#ifndef __noinline__
#define __noinline__ __attribute__((noinline))
#endif
#ifndef __device_builtin__
#define __device_builtin__ __attribute__((device_builtin))
#endif

/* Apple clang ships no CUDA libdevice wrappers. These device overloads are
 * syntax-only equivalents of the declarations supplied by NVIDIA headers. */
__device__ inline double floor(double x) { return __builtin_floor(x); }
__device__ inline float floorf(float x) { return __builtin_floorf(x); }
__device__ inline double sqrt(double x) { return __builtin_sqrt(x); }
__device__ inline float sqrtf(float x) { return __builtin_sqrtf(x); }
__device__ inline double atan2(double y, double x) {
    return __builtin_atan2(y, x);
}
__device__ inline double asin(double x) { return __builtin_asin(x); }
__device__ inline double fmod(double x, double y) {
    return __builtin_fmod(x, y);
}
__device__ inline double fabs(double x) { return __builtin_fabs(x); }
__device__ inline float fabsf(float x) { return __builtin_fabsf(x); }
__device__ inline double sin(double x) { return __builtin_sin(x); }
__device__ inline double cos(double x) { return __builtin_cos(x); }
__device__ inline void *memcpy(void *dst, const void *src, size_t n) {
    return __builtin_memcpy(dst, src, n);
}
__device__ inline void *memset(void *dst, int value, size_t n) {
    return __builtin_memset(dst, value, n);
}

typedef int cudaError_t;
typedef void *cudaStream_t;
typedef void *cudaEvent_t;
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
};
static const cudaError_t cudaSuccess = 0;

typedef struct uint3 { unsigned x, y, z; } uint3;
typedef struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned vx = 1, unsigned vy = 1, unsigned vz = 1)
        : x(vx), y(vy), z(vz) {}
    constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
} dim3;

extern const __device__ __device_builtin__ uint3 threadIdx;
extern const __device__ __device_builtin__ uint3 blockIdx;
extern const __device__ __device_builtin__ uint3 blockDim;
extern const __device__ __device_builtin__ uint3 gridDim;

__device__ unsigned __ballot_sync(unsigned, int);
template <typename T>
__device__ T __shfl_sync(unsigned, T, int, int = 32);
template <typename T>
__device__ T __shfl_down_sync(unsigned, T, unsigned, int = 32);
__device__ void __syncwarp(unsigned = 0xffffffffu);
__device__ void __syncthreads(void);
__device__ int __ffs(int);
template <typename T, typename U>
__device__ T atomicAdd(T *, U);

extern "C" cudaError_t cudaSetDevice(int);
extern "C" cudaError_t cudaMalloc(void **, size_t);
template <typename T>
inline cudaError_t cudaMalloc(T **ptr, size_t bytes) {
    return cudaMalloc(reinterpret_cast<void **>(ptr), bytes);
}
extern "C" cudaError_t cudaFree(void *);
extern "C" cudaError_t cudaMemcpy(void *, const void *, size_t,
                                   cudaMemcpyKind);
extern "C" cudaError_t cudaMemcpyAsync(void *, const void *, size_t,
                                        cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t cudaMemset(void *, int, size_t);
extern "C" cudaError_t cudaStreamCreate(cudaStream_t *);
extern "C" cudaError_t cudaStreamDestroy(cudaStream_t);
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t cudaEventCreate(cudaEvent_t *);
extern "C" cudaError_t cudaEventDestroy(cudaEvent_t);
extern "C" cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t);
extern "C" cudaError_t cudaEventElapsedTime(float *, cudaEvent_t,
                                             cudaEvent_t);
extern "C" const char *cudaGetErrorString(cudaError_t);

extern "C" int cudaConfigureCall(dim3, dim3, size_t, cudaStream_t);
extern "C" int cudaSetupArgument(const void *, size_t, size_t);
extern "C" int cudaLaunch(const void *);

#endif
