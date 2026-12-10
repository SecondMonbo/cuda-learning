#pragma once

#include "math.cuh"
#include <cstddef>

SR_DEVICE inline bool pixel_at(const Camera &camera, Vec2 &center, std::size_t &index)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x >= static_cast<int>(camera.width) || y >= static_cast<int>(camera.height)) return false;
    center = Vec2(x + 0.5f, y + 0.5f);
    index = static_cast<std::size_t>(y) * camera.width + x;
    return true;
}

SR_DEVICE inline float pixel_alpha(const Projected &p, const Vec2 &center)
{
    const float dx = p.mean.x - center.x;
    const float dy = p.mean.y - center.y;
    const float sigma = 0.5f * (p.conic_x * dx * dx + p.conic_z * dy * dy) + p.conic_y * dx * dy;
    const float alpha = p.opacity * __expf(-sigma);
    return sigma < 0.0f || alpha < kAlphaThreshold ? 0.0f : alpha;
}

SR_DEVICE inline Vec3 finish_pixel(Vec3 color, float transmittance, const Vec3 &background)
{
    return color + background * transmittance;
}
