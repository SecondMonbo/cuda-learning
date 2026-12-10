#include "kernels.h"

#include "cuda_check.h"
#include "math.cuh"
#include "exercises/projection.cuh"
#include "exercises/pixel.cuh"
#include "exercises/sh.cuh"
#include "exercises/blend.cuh"
#include "exercises/depth_order.cuh"

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cmath>
#include <cstdint>

namespace
{
SR_DEVICE void project_gaussian(const Gaussian &g, const Camera &camera, Projected &out)
{
    ProjectionView view{};
    if(!project_geometry(g, camera, 0.3f, 0.2f, 100.0f, out, view)) return;
    record_depth(view.mean.z, out);
    out.color = evaluate_color(g, view.rotation, view.mean);
}

__global__ void projection_kernel(
    const Gaussian *gaussians, Camera camera, Projected *projected, float *depth_keys, int *ids, int count)
{
    const int i = gaussian_index();
    if(i < 0 || i >= count) return;
    Projected p;
    project_gaussian(gaussians[i], camera, p);
    projected[i] = p;
    depth_keys[i] = p.depth;
    ids[i] = i;
}

__global__ void rasterize_kernel(
    const Projected *projected, const int *sorted_ids, int count, Camera camera, Vec3 *render)
{
    Vec2 center;
    std::size_t index = 0;
    if(!pixel_at(camera, center, index)) return;

    Vec3 accumulated;
    float transmittance = 1.0f;
    for(int i = 0; i < count; ++i)
        blend_gaussian(projected[depth_order_index(sorted_ids, i)], center, accumulated, transmittance);
    render[index] = finish_pixel(accumulated, transmittance, camera.background);
}
} // namespace

void launch_projection(const Gaussian *d_gaussians, const Camera &camera, Projected *d_projected,
                       float *d_depth_keys, int *d_ids, int count)
{
    if(count <= 0) return;
    constexpr int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    projection_kernel<<<blocks, threads>>>(d_gaussians, camera, d_projected, d_depth_keys, d_ids, count);
    CHECK_CUDA(cudaGetLastError());
}

void launch_rasterize(const Projected *d_projected, const int *d_sorted_ids, int count, const Camera &camera, Vec3 *d_render)
{
    const dim3 threads(kBlockDimX, kBlockDimY);
    const dim3 blocks((camera.width + kBlockDimX - 1) / kBlockDimX,
                      (camera.height + kBlockDimY - 1) / kBlockDimY);
    rasterize_kernel<<<blocks, threads>>>(d_projected, d_sorted_ids, count, camera, d_render);
    CHECK_CUDA(cudaGetLastError());
}
