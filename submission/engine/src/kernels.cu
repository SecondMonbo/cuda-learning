#include "kernels.h"

#include "cuda_check.h"
#include "math.cuh"
#include "exercises/projection.cuh"
#include "exercises/pixel.cuh"
#include "exercises/sh.cuh"
#include "exercises/blend.cuh"
#include "exercises/tiles.cuh"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cmath>
#include <cstdint>

int tile_columns(const Camera &camera)
{
    return camera.width == 0 ? 0 : static_cast<int>((camera.width - 1) / kBlockDimX + 1);
}
int tile_rows(const Camera &camera)
{
    return camera.height == 0 ? 0 : static_cast<int>((camera.height - 1) / kBlockDimY + 1);
}

namespace
{
constexpr int kListThreads = 256;

SR_DEVICE void project_gaussian(const Gaussian &g, const Camera &camera, Projected &out)
{
    ProjectionView view{};
    if(!project_geometry(g, camera, 0.3f, 0.2f, 100.0f, out, view)) return;
    if(!clip_footprint(camera, view, out))
    {
        out = Projected{};
        return;
    }
    out.depth = view.mean.z;
    out.color = evaluate_color(g, view.rotation, view.mean);
}

__global__ void projection_kernel(
    const Gaussian *gaussians, Camera camera, Projected *projected, int count)
{
    const int i = gaussian_index();
    if(i < 0 || i >= count) return;
    project_gaussian(gaussians[i], camera, projected[i]);
}

__global__ void rasterize_kernel(
    const Projected *projected, const int *sorted_ids, const TileRange *ranges, Camera camera, Vec3 *render)
{
    Vec2 center;
    std::size_t index = 0;
    if(!pixel_at(camera, center, index)) return;

    Vec3 accumulated;
    float transmittance = 1.0f;
    blend_tile(projected, sorted_ids, ranges, camera, center, accumulated, transmittance);
    render[index] = finish_pixel(accumulated, transmittance, camera.background);
}
} // namespace

void launch_projection(const Gaussian *d_gaussians, const Camera &camera, Projected *d_projected, int count)
{
    if(count <= 0) return;
    projection_kernel<<<(count - 1) / kListThreads + 1, kListThreads>>>(
        d_gaussians, camera, d_projected, count);
    CHECK_CUDA(cudaGetLastError());
}

void launch_count_tiles(const Projected *projected, Camera camera, uint64_t *counts, int count)
{
    count_tiles_kernel<<<(count - 1) / kListThreads + 1, kListThreads>>>(projected, camera, counts, count);
    CHECK_CUDA(cudaGetLastError());
}

void launch_emit_tiles(const Projected *projected, Camera camera, const uint64_t *ends,
                       uint64_t *keys, int *ids, int count)
{
    emit_tiles_kernel<<<(count - 1) / kListThreads + 1, kListThreads>>>(
        projected, camera, tile_columns(camera), ends, keys, ids, count);
    CHECK_CUDA(cudaGetLastError());
}

void launch_find_tile_ranges(const uint64_t *keys, int count, TileRange *ranges)
{
    find_tile_ranges_kernel<<<(count - 1) / kListThreads + 1, kListThreads>>>(keys, count, ranges);
    CHECK_CUDA(cudaGetLastError());
}

void launch_rasterize(const Projected *d_projected, const int *d_sorted_ids,
                      const TileRange *d_ranges, const Camera &camera, Vec3 *d_render)
{
    const dim3 threads(kBlockDimX, kBlockDimY);
    const dim3 blocks(tile_columns(camera), tile_rows(camera));
    rasterize_kernel<<<blocks, threads>>>(d_projected, d_sorted_ids, d_ranges, camera, d_render);
    CHECK_CUDA(cudaGetLastError());
}
