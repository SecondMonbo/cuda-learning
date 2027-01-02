#include "render_pipeline.h"

#include "cuda_check.h"
#include "kernels.h"
#include "math.cuh"

#include <climits>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "exercises/tile_sort.cuh"
#include <cuda_runtime.h>

namespace
{
bool finite_vec3(const Vec3 &v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

int checked_gaussian_count(const std::vector<Gaussian> &gaussians)
{
    if(gaussians.size() > static_cast<std::size_t>(INT_MAX))
        throw std::runtime_error("Too many Gaussians for the current renderer.");

    for(std::size_t i = 0; i < gaussians.size(); ++i)
    {
        const Gaussian &g = gaussians[i];
        const bool finite_quaternion =
            std::isfinite(g.quat.w) && std::isfinite(g.quat.x) &&
            std::isfinite(g.quat.y) && std::isfinite(g.quat.z);
        if(!finite_vec3(g.position) || !finite_vec3(g.scale) ||
           !finite_quaternion || !finite_vec3(g.color) ||
           !std::isfinite(g.opacity) || g.opacity < 0.0f || g.opacity > 1.0f)
        {
            throw std::runtime_error("Invalid Gaussian values at index " + std::to_string(i) + ".");
        }
        if(g.has_sh_rest)
        {
            for(int coefficient = 0; coefficient < kSHRestCount; ++coefficient)
            {
                if(!finite_vec3(g.sh_rest[coefficient]))
                    throw std::runtime_error("Invalid SH coefficient in Gaussian " + std::to_string(i) + ".");
            }
        }
    }
    return static_cast<int>(gaussians.size());
}

struct FrameEvents
{
    cudaEvent_t events[5]{};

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

RenderPipeline::RenderPipeline(const std::vector<Gaussian> &gaussians)
    : gaussian_count_(checked_gaussian_count(gaussians))
{
    const std::size_t count = gaussians.size();
    if(count == 0) return;

    try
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
    catch(...)
    {
        if(d_scan_storage_) cudaFree(d_scan_storage_);
        if(d_tile_ends_) cudaFree(d_tile_ends_);
        if(d_tile_counts_) cudaFree(d_tile_counts_);
        if(d_projected_) cudaFree(d_projected_);
        if(d_gaussians_) cudaFree(d_gaussians_);
        d_scan_storage_ = nullptr;
        d_tile_ends_ = nullptr;
        d_tile_counts_ = nullptr;
        d_projected_ = nullptr;
        d_gaussians_ = nullptr;
        throw;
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
    if(camera.width == 0 || camera.height == 0)
        throw std::runtime_error("Camera width and height must be positive.");
    if(camera.width > static_cast<uint32_t>(INT_MAX) ||
       camera.height > static_cast<uint32_t>(INT_MAX))
        throw std::runtime_error("Camera dimensions exceed the renderer's integer limits.");
    if(!std::isfinite(camera.fx) || !std::isfinite(camera.fy) ||
       !std::isfinite(camera.cx) || !std::isfinite(camera.cy) ||
       camera.fx <= 0.0f || camera.fy <= 0.0f ||
       !finite_vec3(camera.background))
        throw std::runtime_error("Camera intrinsics and background must contain finite values.");
    for(int i = 0; i < 16; ++i)
        if(!std::isfinite(camera.viewmat[i]))
            throw std::runtime_error("Camera view matrix must contain finite values.");

    const uint64_t columns = (static_cast<uint64_t>(camera.width) - 1) / kBlockDimX + 1;
    const uint64_t rows = (static_cast<uint64_t>(camera.height) - 1) / kBlockDimY + 1;
    if(columns * rows > static_cast<uint64_t>(INT_MAX))
        throw std::runtime_error("Too many image tiles for the current renderer.");

    const uint64_t pixel_count_64 = static_cast<uint64_t>(camera.width) * camera.height;
    if(pixel_count_64 > std::numeric_limits<std::size_t>::max() / sizeof(Vec3))
        throw std::runtime_error("Image dimensions exceed the host address space.");
    const std::size_t pixel_count = static_cast<std::size_t>(pixel_count_64);
    image_.resize(pixel_count);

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
    {
        timer.record(4);
        CHECK_CUDA(cudaEventSynchronize(timer.events[4]));
        *timings = {timer.elapsed(0, 1), timer.elapsed(1, 2),
                    timer.elapsed(2, 3), timer.elapsed(0, 4)};
    }
}
