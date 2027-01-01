#pragma once

#include "exercises/projection.cuh"
#include "exercises/blend.cuh"

SR_DEVICE inline bool clip_footprint(const Camera &camera, const ProjectionView &view, Projected &out)
{
    if(camera.width == 0 || camera.height == 0 ||
       !isfinite(out.mean.x) || !isfinite(out.mean.y) ||
       !isfinite(out.opacity) || !isfinite(view.mean.z) ||
       !isfinite(view.variance_x) || !isfinite(view.variance_y) ||
       !isfinite(out.conic_x) || !isfinite(out.conic_y) || !isfinite(out.conic_z) ||
       view.mean.z <= 0.0f || out.opacity < kAlphaThreshold ||
       view.variance_x <= 0.0f || view.variance_y <= 0.0f)
    {
        return false;
    }

    const float cutoff = logf(out.opacity / kAlphaThreshold);
    if(!isfinite(cutoff) || cutoff < 0.0f) return false;

    const float radius_x = sqrtf(2.0f * cutoff * view.variance_x) * (1.0f + 1e-5f) + 1e-4f;
    const float radius_y = sqrtf(2.0f * cutoff * view.variance_y) * (1.0f + 1e-5f) + 1e-4f;
    if(!isfinite(radius_x) || !isfinite(radius_y)) return false;

    out.radius_x = radius_x;
    out.radius_y = radius_y;

    const float width = static_cast<float>(camera.width);
    const float height = static_cast<float>(camera.height);
    const float half_pixel = 0.5f;
    if(out.mean.x + radius_x < half_pixel ||
       out.mean.y + radius_y < half_pixel ||
       out.mean.x - radius_x > static_cast<float>(width) - half_pixel ||
       out.mean.y - radius_y > static_cast<float>(height) - half_pixel)
    {
        return false;
    }
    return true;
}

struct TileBounds
{
    int x0, y0, x1, y1; // exclusive upper bounds
};

SR_DEVICE inline TileBounds covered_tiles(const Projected &p, const Camera &camera)
{
    if(p.opacity == 0.0f || camera.width == 0 || camera.height == 0 ||
       !isfinite(p.mean.x) || !isfinite(p.mean.y) ||
       !isfinite(p.radius_x) || !isfinite(p.radius_y) ||
       p.radius_x < 0.0f || p.radius_y < 0.0f)
    {
        return {};
    }

    const int width = static_cast<int>(camera.width);
    const int height = static_cast<int>(camera.height);
    const float pixel_min_x = p.mean.x - p.radius_x - 0.5f;
    const float pixel_min_y = p.mean.y - p.radius_y - 0.5f;
    const float pixel_max_x = p.mean.x + p.radius_x - 0.5f;
    const float pixel_max_y = p.mean.y + p.radius_y - 0.5f;

    const int x0 = (pixel_min_x <= 0.0f)
                       ? 0
                       : ((pixel_min_x >= static_cast<float>(width))
                              ? width
                              : static_cast<int>(ceilf(pixel_min_x)));
    const int y0 = (pixel_min_y <= 0.0f)
                       ? 0
                       : ((pixel_min_y >= static_cast<float>(height))
                              ? height
                              : static_cast<int>(ceilf(pixel_min_y)));
    const int x1 = (pixel_max_x < 0.0f)
                       ? 0
                       : ((pixel_max_x >= static_cast<float>(width - 1))
                              ? width
                              : static_cast<int>(floorf(pixel_max_x)) + 1);
    const int y1 = (pixel_max_y < 0.0f)
                       ? 0
                       : ((pixel_max_y >= static_cast<float>(height - 1))
                              ? height
                              : static_cast<int>(floorf(pixel_max_y)) + 1);
    if(x1 <= x0 || y1 <= y0) return {};

    const int tile_x0 = x0 / kBlockDimX;
    const int tile_y0 = y0 / kBlockDimY;
    const int tile_x1 = (x1 - 1) / kBlockDimX + 1;
    const int tile_y1 = (y1 - 1) / kBlockDimY + 1;
    return {tile_x0, tile_y0, tile_x1, tile_y1};
}

__global__ void count_tiles_kernel(
    const Projected *projected, Camera camera, uint64_t *counts, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= count) return;
    const TileBounds bounds = covered_tiles(projected[i], camera);
    const uint64_t width = static_cast<uint64_t>(bounds.x1 - bounds.x0);
    const uint64_t height = static_cast<uint64_t>(bounds.y1 - bounds.y0);
    counts[i] = width * height;
}

__global__ void emit_tiles_kernel(
    const Projected *projected, Camera camera, int columns, const uint64_t *ends,
    uint64_t *keys, int *ids, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= count) return;
    const Projected &p = projected[i];
    const TileBounds bounds = covered_tiles(p, camera);
    const uint64_t tile_count = static_cast<uint64_t>(bounds.x1 - bounds.x0) *
                                static_cast<uint64_t>(bounds.y1 - bounds.y0);
    if(tile_count == 0) return;

    const uint64_t end = ends[i];
    uint64_t output = end - tile_count;
    const uint64_t depth_bits = static_cast<uint64_t>(__float_as_uint(p.depth));
    for(int y = bounds.y0; y < bounds.y1; ++y)
    {
        for(int x = bounds.x0; x < bounds.x1; ++x)
        {
            const uint64_t tile_id = static_cast<uint64_t>(y) * columns + x;
            keys[output] = (tile_id << 32) | depth_bits;
            ids[output] = i;
            ++output;
        }
    }
}

__global__ void find_tile_ranges_kernel(const uint64_t *keys, int count, TileRange *ranges)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= count) return;
    const uint32_t tile_id = static_cast<uint32_t>(keys[i] >> 32);
    const bool first = (i == 0) ||
                       (static_cast<uint32_t>(keys[i - 1] >> 32) != tile_id);
    const bool last = (i == count - 1) ||
                      (static_cast<uint32_t>(keys[i + 1] >> 32) != tile_id);
    if(first) ranges[tile_id].begin = i;
    if(last) ranges[tile_id].end = i + 1;
}

SR_DEVICE inline void blend_tile(const Projected *projected, const int *sorted_ids,
                                 const TileRange *ranges, const Camera &camera, const Vec2 &center,
                                 Vec3 &accumulated, float &transmittance)
{
    const int columns = static_cast<int>((camera.width - 1) / kBlockDimX + 1);
    const int tile_id = static_cast<int>(blockIdx.y) * columns + blockIdx.x;
    const TileRange range = ranges[tile_id];
    for(int i = range.begin; i < range.end; ++i)
    {
        if(transmittance <= kAlphaThreshold) break;

        const Projected &p = projected[sorted_ids[i]];
        if(p.opacity == 0.0f ||
           fabsf(center.x - p.mean.x) > p.radius_x ||
           fabsf(center.y - p.mean.y) > p.radius_y)
        {
            continue;
        }
        blend_gaussian(p, center, accumulated, transmittance);
    }
}
