#pragma once

#include "exercises/projection.cuh"
#include "exercises/blend.cuh"

SR_DEVICE inline bool clip_footprint(const Camera &camera, const ProjectionView &view, Projected &out)
{
    // TODO 从 alpha 截断阈值推导覆盖半径。完全离屏时返回 false。
    return false;
}

struct TileBounds
{
    int x0, y0, x1, y1; // exclusive upper bounds
};

SR_DEVICE inline TileBounds covered_tiles(const Projected &p, const Camera &camera)
{
    if(p.opacity == 0.0f) return {};
    // TODO 求包围盒覆盖的像素区间，考虑采样中心 x+0.5、y+0.5 及图像边界。
    // TODO 换算为 tile 半开区间 [x0,x1) × [y0,y1)，空交集返回空区间。
    return {};
}

__global__ void count_tiles_kernel(
    const Projected *projected, Camera camera, uint64_t *counts, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= count) return;
    const TileBounds bounds = covered_tiles(projected[i], camera);
    // TODO 用 tile 半开区间的宽和高计算当前高斯的交集数。
    counts[i] = 0;
}

__global__ void emit_tiles_kernel(
    const Projected *projected, Camera camera, int columns, const uint64_t *ends,
    uint64_t *keys, int *ids, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= count) return;
    const Projected &p = projected[i];
    const TileBounds bounds = covered_tiles(p, camera);
    // TODO 从 inclusive scan 得到起点，逐个写入 (tile_id, depth) 复合键与高斯编号。
    // 高 32 位存 tile 编号，低 32 位存正的深度浮点位模式。
}

__global__ void find_tile_ranges_kernel(const uint64_t *keys, int count, TileRange *ranges)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= count) return;
    // TODO 比较当前键与相邻键的 tile 编号，写入每个分组的 begin 和 end。
}

SR_DEVICE inline void blend_tile(const Projected *projected, const int *sorted_ids,
                                 const TileRange *ranges, const Vec2 &center,
                                 Vec3 &accumulated, float &transmittance)
{
    // TODO 根据 blockIdx 查找本 tile 的候选区间，并按已排序的索引访问。
    // TODO 用像素包围盒判断跳过候选，并在剩余透射率足够小时提前结束。
}
