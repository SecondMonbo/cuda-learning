#include "kernels.h"

#include "cuda_check.h"
#include "math.cuh"
#include "exercises/projection.cuh"
#include "exercises/pixel.cuh"
#include "exercises/sh.cuh"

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
    out.color = evaluate_color(g, view.rotation, view.mean);
}

__global__ void projection_kernel(Gaussian gaussian, Camera camera, Projected *projected)
{
    project_gaussian(gaussian, camera, *projected);
}

__global__ void rasterize_kernel(
    const Projected *projected, Camera camera, Vec3 *render)
{
    Vec2 center;
    std::size_t index = 0;
    if(!pixel_at(camera, center, index)) return;

    const float alpha = pixel_alpha(*projected, center);
    render[index] = finish_pixel(projected->color * alpha, 1.0f - alpha, camera.background);
}
} // namespace

void launch_projection(const Gaussian &gaussian, const Camera &camera, Projected *d_projected)
{
    projection_kernel<<<1, 1>>>(gaussian, camera, d_projected);
    CHECK_CUDA(cudaGetLastError());
}

void launch_rasterize(const Projected *d_projected, const Camera &camera, Vec3 *d_render)
{
    const dim3 threads(kBlockDimX, kBlockDimY);
    const dim3 blocks((camera.width + kBlockDimX - 1) / kBlockDimX,
                      (camera.height + kBlockDimY - 1) / kBlockDimY);
    rasterize_kernel<<<blocks, threads>>>(d_projected, camera, d_render);
    CHECK_CUDA(cudaGetLastError());
}
