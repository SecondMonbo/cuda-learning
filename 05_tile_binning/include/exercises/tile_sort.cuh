#pragma once

#include <cstdint>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>

inline cudaError_t scan_tile_counts(void *storage, std::size_t &bytes,
                                    const uint64_t *counts, uint64_t *ends, int count)
{
    // TODO 用 CUB InclusiveSum 将每个高斯的覆盖数量转换为写入区间的末端。
    if(!storage)
    {
        bytes = 1;
        return cudaSuccess;
    }
    return cudaMemsetAsync(ends, 0, static_cast<std::size_t>(count) * sizeof(uint64_t));
}

inline cudaError_t sort_tile_pairs(void *storage, std::size_t &bytes,
                                   const uint64_t *keys, uint64_t *sorted_keys,
                                   const int *ids, int *sorted_ids, int count)
{
    // TODO 用 CUB SortPairs 按 uint64_t 复合键排序，值是高斯索引。
    if(!storage)
    {
        bytes = 1;
        return cudaSuccess;
    }
    const auto key_status = cudaMemsetAsync(sorted_keys, 0, static_cast<std::size_t>(count) * sizeof(uint64_t));
    if(key_status != cudaSuccess) return key_status;
    return cudaMemsetAsync(sorted_ids, 0, static_cast<std::size_t>(count) * sizeof(int));
}
