#include "render_pipeline.h"

#include "cuda_check.h"
#include "kernels.h"

#include "exercises/depth_order.cuh"
#include <cuda_runtime.h>

namespace
{
struct FrameEvents
{
    cudaEvent_t events[4]{};

    ~FrameEvents()
    {
        for(cudaEvent_t event : events)
            if(event) cudaEventDestroy(event);
    }

    void record(int index) { CHECK_CUDA(cudaEventRecord(events[index])); }

    float elapsed(int begin, int end) const
    {
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, events[begin], events[end]));
        return ms;
    }
};
} // namespace

RenderPipeline::RenderPipeline(const std::vector<Gaussian> &gaussians) : gaussian_count_(static_cast<int>(gaussians.size()))
{
    const std::size_t count = gaussians.size();
    if(count > 0)
    {
        CHECK_CUDA(cudaMalloc(&d_gaussians_, count * sizeof(Gaussian)));
        CHECK_CUDA(cudaMemcpy(d_gaussians_, gaussians.data(), count * sizeof(Gaussian), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_projected_, count * sizeof(Projected)));
        CHECK_CUDA(cudaMalloc(&d_depth_keys_, count * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sorted_depth_keys_, count * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ids_, count * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_sorted_ids_, count * sizeof(int)));
        CHECK_CUDA(sort_depth_pairs(
            nullptr, sort_storage_bytes_, d_depth_keys_, d_sorted_depth_keys_, d_ids_, d_sorted_ids_, gaussian_count_));
        CHECK_CUDA(cudaMalloc(&d_sort_storage_, sort_storage_bytes_));
    }
}

RenderPipeline::~RenderPipeline()
{
    if(d_sort_storage_) cudaFree(d_sort_storage_);
    if(d_sorted_ids_) cudaFree(d_sorted_ids_);
    if(d_ids_) cudaFree(d_ids_);
    if(d_sorted_depth_keys_) cudaFree(d_sorted_depth_keys_);
    if(d_depth_keys_) cudaFree(d_depth_keys_);
    if(d_render_)    cudaFree(d_render_);
    if(d_projected_) cudaFree(d_projected_);
    if(d_gaussians_) cudaFree(d_gaussians_);
}

void RenderPipeline::render(const Camera &camera, FrameTimings *timings)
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
    FrameEvents timer;
    if(timings)
    {
        for(cudaEvent_t &event : timer.events) CHECK_CUDA(cudaEventCreate(&event));
        timer.record(0);
    }
    launch_projection(d_gaussians_, camera, d_projected_, d_depth_keys_, d_ids_, count);
    if(timings) timer.record(1);
    if(count > 0)
        CHECK_CUDA(sort_depth_pairs(
            d_sort_storage_, sort_storage_bytes_, d_depth_keys_, d_sorted_depth_keys_, d_ids_, d_sorted_ids_, count));
    if(timings) timer.record(2);
    launch_rasterize(d_projected_, d_sorted_ids_, count, camera, d_render_);
    if(timings) timer.record(3);
    CHECK_CUDA(cudaMemcpy(image_.data(), d_render_, pixel_count * sizeof(Vec3), cudaMemcpyDeviceToHost));
    if(timings)
        *timings = {timer.elapsed(0, 1), timer.elapsed(1, 2), timer.elapsed(2, 3), timer.elapsed(0, 3)};
}
