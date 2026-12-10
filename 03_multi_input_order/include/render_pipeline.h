#pragma once

#include "simple_types.h"

#include <cstddef>
#include <vector>

class RenderPipeline
{
public:
    explicit RenderPipeline(const std::vector<Gaussian> &gaussians);
    ~RenderPipeline();

    RenderPipeline(const RenderPipeline &) = delete;
    RenderPipeline &operator=(const RenderPipeline &) = delete;

    void render(const Camera &camera);

    const std::vector<Vec3> &image() const { return image_; }
    int gaussian_count() const { return gaussian_count_; }

private:
    int gaussian_count_ = 0;
    Gaussian *d_gaussians_   = nullptr;
    Projected *d_projected_  = nullptr;
    Vec3 *d_render_          = nullptr;
    std::size_t pixel_cap_   = 0;
    std::vector<Vec3> image_;
};
