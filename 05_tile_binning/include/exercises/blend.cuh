#pragma once

#include "exercises/pixel.cuh"

SR_DEVICE inline int gaussian_index()
{
    return blockIdx.x * blockDim.x + threadIdx.x;
}

SR_DEVICE inline void blend_gaussian(const Projected &p, const Vec2 &center,
                                    Vec3 &accumulated, float &transmittance)
{
    if(p.opacity == 0.0f) return;
    const float alpha = pixel_alpha(p, center);
    if(alpha == 0.0f) return;
    accumulated = accumulated + p.color * (alpha * transmittance);
    transmittance *= 1.0f - alpha;
}

SR_DEVICE inline void blend_in_input_order(const Projected *projected, int count, const Vec2 &center,
                                           Vec3 &accumulated, float &transmittance)
{
    for(int i = 0; i < count; ++i)
        blend_gaussian(projected[i], center, accumulated, transmittance);
}
