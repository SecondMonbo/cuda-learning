#pragma once

#include "simple_types.h"

#include <cstddef>
#include <vector>

class RenderPipeline
{
public:
    explicit RenderPipeline(const Gaussian &gaussian);
    ~RenderPipeline();

    RenderPipeline(const RenderPipeline &) = delete;
    RenderPipeline &operator=(const RenderPipeline &) = delete;

    void render(const Camera &camera);

    const std::vector<Vec3> &image() const { return image_; }
    int gaussian_count() const { return 1; }

private:
    Gaussian gaussian_;
    Projected *d_projected_  = nullptr;
    Vec3 *d_render_          = nullptr;
    std::size_t pixel_cap_   = 0;
    std::vector<Vec3> image_;
};
