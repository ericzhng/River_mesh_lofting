#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

// Aborts with file/line on any CUDA runtime error. Fine for a dev tool; swap for
// exceptions if the viewer ever needs to recover.
#define CUDA_CHECK(call)                                                         \
    do {                                                                         \
        cudaError_t err__ = (call);                                              \
        if (err__ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s (%s) at %s:%d\n",                \
                         cudaGetErrorName(err__), cudaGetErrorString(err__),     \
                         __FILE__, __LINE__);                                    \
            std::exit(EXIT_FAILURE);                                             \
        }                                                                        \
    } while (0)
