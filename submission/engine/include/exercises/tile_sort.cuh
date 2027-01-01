#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>

inline cudaError_t scan_tile_counts(void *storage, std::size_t &bytes,
                                    const uint64_t *counts, uint64_t *ends, int count)
{
    if(count < 0) return cudaErrorInvalidValue;
    if(count == 0)
    {
        bytes = 0;
        return cudaSuccess;
    }
    return cub::DeviceScan::InclusiveSum(storage, bytes, counts, ends, count);
}

inline cudaError_t sort_tile_pairs(void *storage, std::size_t &bytes,
                                   const uint64_t *keys, uint64_t *sorted_keys,
                                   const int *ids, int *sorted_ids, int count)
{
    if(count < 0) return cudaErrorInvalidValue;
    if(count == 0)
    {
        bytes = 0;
        return cudaSuccess;
    }
    return cub::DeviceRadixSort::SortPairs(
        storage, bytes, keys, sorted_keys, ids, sorted_ids, count);
}
