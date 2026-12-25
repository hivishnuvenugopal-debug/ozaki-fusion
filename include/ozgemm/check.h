// Error checks for test and benchmark programs: print where a CUDA or cuBLAS
// call failed and stop. Library code must return errors to its caller instead.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define OZGEMM_CHECK_CUDA(call)                                           \
  do {                                                                    \
    const cudaError_t err_ = (call);                                      \
    if (err_ != cudaSuccess) {                                            \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__,  \
                   #call, cudaGetErrorString(err_));                      \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

// cuBLAS has its own status type.
#define OZGEMM_CHECK_CUBLAS(call)                                         \
  do {                                                                    \
    const cublasStatus_t err_ = (call);                                   \
    if (err_ != CUBLAS_STATUS_SUCCESS) {                                  \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__,  \
                   #call, cublasGetStatusString(err_));                   \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)
