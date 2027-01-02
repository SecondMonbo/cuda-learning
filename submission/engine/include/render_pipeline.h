#pragma once

#include "simple_types.h"

#include <cstddef>
#include <vector>

struct FrameTimings
{
    float projection_ms = 0.0f;
    float preparation_ms = 0.0f;
    float rasterize_ms = 0.0f;
    float pipeline_ms = 0.0f;
};

class RenderPipeline
{
public:
    explicit RenderPipeline(const std::vector<Gaussian> &gaussians);
    ~RenderPipeline();

    RenderPipeline(const RenderPipeline &) = delete;
    RenderPipeline &operator=(const RenderPipeline &) = delete;

    void render(const Camera &camera, FrameTimings *timings = nullptr);

    const std::vector<Vec3> &image() const { return image_; }
    int gaussian_count() const { return gaussian_count_; }

private:
    void build_tile_lists(const Camera &camera);

    uint64_t *d_tile_counts_ = nullptr;
    uint64_t *d_tile_ends_ = nullptr;
    TileRange *d_tile_ranges_ = nullptr;
    std::size_t tile_capacity_ = 0;
    uint64_t *d_keys_ = nullptr;
    uint64_t *d_sorted_keys_ = nullptr;
    int intersection_capacity_ = 0;
    void *d_scan_storage_ = nullptr;
    std::size_t scan_storage_bytes_ = 0;
    int *d_ids_ = nullptr;
    int *d_sorted_ids_ = nullptr;
    void *d_sort_storage_ = nullptr;
    std::size_t sort_storage_bytes_ = 0;
    int gaussian_count_ = 0;
    Gaussian *d_gaussians_   = nullptr;
    Projected *d_projected_  = nullptr;
    Vec3 *d_render_          = nullptr;
    std::size_t pixel_cap_   = 0;
    std::vector<Vec3> image_;
};
