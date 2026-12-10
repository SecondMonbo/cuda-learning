#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#define CHECK_CUDA(expr)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        const cudaError_t err__ = (expr);                                                                              \
        if(err__ != cudaSuccess)                                                                                       \
        {                                                                                                              \
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": CUDA error: " +       \
                                     cudaGetErrorString(err__));                                                       \
        }                                                                                                              \
    } while(0)
