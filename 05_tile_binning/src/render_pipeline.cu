#include "render_pipeline.h"

#include "cuda_check.h"
#include "kernels.h"

#include <climits>
#include <stdexcept>

#include "exercises/tile_sort.cuh"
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
        CHECK_CUDA(cudaMalloc(&d_tile_counts_, count * sizeof(uint64_t)));
        CHECK_CUDA(cudaMalloc(&d_tile_ends_, count * sizeof(uint64_t)));
        CHECK_CUDA(scan_tile_counts(
            nullptr, scan_storage_bytes_, d_tile_counts_, d_tile_ends_, gaussian_count_));
        CHECK_CUDA(cudaMalloc(&d_scan_storage_, scan_storage_bytes_));
    }
}

RenderPipeline::~RenderPipeline()
{
    if(d_sort_storage_) cudaFree(d_sort_storage_);
    if(d_sorted_ids_) cudaFree(d_sorted_ids_);
    if(d_ids_) cudaFree(d_ids_);
    if(d_scan_storage_) cudaFree(d_scan_storage_);
    if(d_sorted_keys_) cudaFree(d_sorted_keys_);
    if(d_keys_) cudaFree(d_keys_);
    if(d_tile_ranges_) cudaFree(d_tile_ranges_);
    if(d_tile_ends_) cudaFree(d_tile_ends_);
    if(d_tile_counts_) cudaFree(d_tile_counts_);
    if(d_render_)    cudaFree(d_render_);
    if(d_projected_) cudaFree(d_projected_);
    if(d_gaussians_) cudaFree(d_gaussians_);
}

void RenderPipeline::build_tile_lists(const Camera &camera)
{
    const std::size_t tile_count = static_cast<std::size_t>(tile_columns(camera)) * tile_rows(camera);
    if(tile_count > tile_capacity_)
    {
        if(d_tile_ranges_) CHECK_CUDA(cudaFree(d_tile_ranges_));
        d_tile_ranges_ = nullptr;
        CHECK_CUDA(cudaMalloc(&d_tile_ranges_, tile_count * sizeof(TileRange)));
        tile_capacity_ = tile_count;
    }
    CHECK_CUDA(cudaMemset(d_tile_ranges_, 0, tile_count * sizeof(TileRange)));
    if(gaussian_count_ == 0) return;

    launch_count_tiles(d_projected_, camera, d_tile_counts_, gaussian_count_);
    CHECK_CUDA(scan_tile_counts(
        d_scan_storage_, scan_storage_bytes_, d_tile_counts_, d_tile_ends_, gaussian_count_));

    // CUB's host launch needs the number of items in this frame.
    uint64_t intersections = 0;
    CHECK_CUDA(cudaMemcpy(&intersections, d_tile_ends_ + gaussian_count_ - 1,
                          sizeof(intersections), cudaMemcpyDeviceToHost));
    if(intersections == 0) return;
    if(intersections > INT_MAX) throw std::runtime_error("Too many Gaussian-tile intersections.");
    const int count = static_cast<int>(intersections);

    if(count > intersection_capacity_)
    {
        intersection_capacity_ = 0;
        if(d_keys_) CHECK_CUDA(cudaFree(d_keys_));
        d_keys_ = nullptr;
        if(d_sorted_keys_) CHECK_CUDA(cudaFree(d_sorted_keys_));
        d_sorted_keys_ = nullptr;
        if(d_ids_) CHECK_CUDA(cudaFree(d_ids_));
        d_ids_ = nullptr;
        if(d_sorted_ids_) CHECK_CUDA(cudaFree(d_sorted_ids_));
        d_sorted_ids_ = nullptr;
        if(d_sort_storage_) CHECK_CUDA(cudaFree(d_sort_storage_));
        d_sort_storage_ = nullptr;

        CHECK_CUDA(cudaMalloc(&d_keys_, count * sizeof(uint64_t)));
        CHECK_CUDA(cudaMalloc(&d_sorted_keys_, count * sizeof(uint64_t)));
        CHECK_CUDA(cudaMalloc(&d_ids_, count * sizeof(int)));
        CHECK_CUDA(cudaMemset(d_keys_, 0, count * sizeof(uint64_t)));
        CHECK_CUDA(cudaMemset(d_ids_, 0, count * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_sorted_ids_, count * sizeof(int)));
        CHECK_CUDA(sort_tile_pairs(
            nullptr, sort_storage_bytes_, d_keys_, d_sorted_keys_, d_ids_, d_sorted_ids_, count));
        CHECK_CUDA(cudaMalloc(&d_sort_storage_, sort_storage_bytes_));
        intersection_capacity_ = count;
    }

    launch_emit_tiles(d_projected_, camera, d_tile_ends_, d_keys_, d_ids_, gaussian_count_);
    CHECK_CUDA(sort_tile_pairs(
        d_sort_storage_, sort_storage_bytes_, d_keys_, d_sorted_keys_, d_ids_, d_sorted_ids_, count));
    launch_find_tile_ranges(d_sorted_keys_, count, d_tile_ranges_);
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
    launch_projection(d_gaussians_, camera, d_projected_, count);
    if(timings) timer.record(1);
    build_tile_lists(camera);
    if(timings) timer.record(2);
    launch_rasterize(d_projected_, d_sorted_ids_, d_tile_ranges_, camera, d_render_);
    if(timings) timer.record(3);
    CHECK_CUDA(cudaMemcpy(image_.data(), d_render_, pixel_count * sizeof(Vec3), cudaMemcpyDeviceToHost));
    if(timings)
        *timings = {timer.elapsed(0, 1), timer.elapsed(1, 2), timer.elapsed(2, 3), timer.elapsed(0, 3)};
}
