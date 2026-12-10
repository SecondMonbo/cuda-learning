#pragma once

#include "simple_types.h"

#include <cstddef>
#include <vector>

struct FrameTimings
{
    float projection_ms = 0.0f;
    float preparation_ms = 0.0f;
    float rasterize_ms = 0.0f;
    float gpu_ms = 0.0f;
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
    float *d_depth_keys_ = nullptr;
    float *d_sorted_depth_keys_ = nullptr;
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
