#include "render_pipeline.h"

#include "cuda_check.h"
#include "kernels.h"

#include <cuda_runtime.h>

RenderPipeline::RenderPipeline(const Gaussian &gaussian) : gaussian_(gaussian)
{
    CHECK_CUDA(cudaMalloc(&d_projected_, sizeof(Projected)));
}

RenderPipeline::~RenderPipeline()
{
    if(d_render_)    cudaFree(d_render_);
    if(d_projected_) cudaFree(d_projected_);
}

void RenderPipeline::render(const Camera &camera)
{
    const std::size_t pixel_count = static_cast<std::size_t>(camera.width) * camera.height;
    image_.resize(pixel_count);
    if(pixel_count == 0) return;

    if(pixel_count > pixel_cap_)
    {
        if(d_render_) cudaFree(d_render_);
        d_render_  = nullptr;
        CHECK_CUDA(cudaMalloc(&d_render_, pixel_count * sizeof(Vec3)));
        CHECK_CUDA(cudaMemset(d_render_, 0, pixel_count * sizeof(Vec3)));
        pixel_cap_ = pixel_count;
    }

    launch_projection(gaussian_, camera, d_projected_);
    launch_rasterize(d_projected_, gaussian_.color, camera, d_render_);
    CHECK_CUDA(cudaMemcpy(image_.data(), d_render_, pixel_count * sizeof(Vec3), cudaMemcpyDeviceToHost));
}
