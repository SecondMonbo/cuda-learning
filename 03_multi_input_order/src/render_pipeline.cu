#include "render_pipeline.h"

#include "cuda_check.h"
#include "kernels.h"

#include <cuda_runtime.h>

RenderPipeline::RenderPipeline(const std::vector<Gaussian> &gaussians) : gaussian_count_(static_cast<int>(gaussians.size()))
{
    const std::size_t count = gaussians.size();
    if(count > 0)
    {
        CHECK_CUDA(cudaMalloc(&d_gaussians_, count * sizeof(Gaussian)));
        CHECK_CUDA(cudaMemcpy(d_gaussians_, gaussians.data(), count * sizeof(Gaussian), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_projected_, count * sizeof(Projected)));
        CHECK_CUDA(cudaMemset(d_projected_, 0, count * sizeof(Projected)));
    }
}

RenderPipeline::~RenderPipeline()
{
    if(d_render_)    cudaFree(d_render_);
    if(d_projected_) cudaFree(d_projected_);
    if(d_gaussians_) cudaFree(d_gaussians_);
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

    const int count = gaussian_count_;
    launch_projection(d_gaussians_, camera, d_projected_, count);
    launch_rasterize(d_projected_, count, camera, d_render_);
    CHECK_CUDA(cudaMemcpy(image_.data(), d_render_, pixel_count * sizeof(Vec3), cudaMemcpyDeviceToHost));
}
