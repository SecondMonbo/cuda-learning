#pragma once

#include "simple_types.h"
#include <cub/device/device_radix_sort.cuh>

SR_DEVICE inline void record_depth(float camera_z, Projected &p)
{
    // TODO 保存当前相机空间深度，供本帧排序使用。
}

SR_DEVICE inline int depth_order_index(const int *sorted_ids, int i)
{
    // TODO 从已排序索引数组获取本次访问的高斯编号。
    return i;
}

inline cudaError_t sort_depth_pairs(void *storage, std::size_t &bytes,
                                    const float *keys, float *sorted_keys,
                                    const int *ids, int *sorted_ids, int count)
{
    // TODO 用 CUB 按 float 深度升序排列键值对。storage 为空时只查询临时空间大小。
    if(!storage)
    {
        bytes = 1;
        return cudaSuccess;
    }
    // 占位行为保留输入顺序，便于直接复现上一课的遮挡问题。
    return cudaMemcpyAsync(sorted_ids, ids, static_cast<std::size_t>(count) * sizeof(int), cudaMemcpyDeviceToDevice);
}
