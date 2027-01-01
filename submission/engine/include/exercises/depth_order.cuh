#pragma once

#include "simple_types.h"
#include <cub/device/device_radix_sort.cuh>

SR_DEVICE inline void record_depth(float camera_z, Projected &p)
{
    p.depth = camera_z;
}

SR_DEVICE inline int depth_order_index(const int *sorted_ids, int i)
{
    return sorted_ids[i];
}

inline cudaError_t sort_depth_pairs(void *storage, std::size_t &bytes,
                                    const float *keys, float *sorted_keys,
                                    const int *ids, int *sorted_ids, int count)
{
    return cub::DeviceRadixSort::SortPairs(storage, bytes, keys, sorted_keys, ids, sorted_ids, count);
}
