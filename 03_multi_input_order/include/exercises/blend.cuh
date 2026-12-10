#pragma once

#include "exercises/pixel.cuh"

SR_DEVICE inline int gaussian_index()
{
    // TODO 用一维 block 与 thread 下标计算本线程的高斯编号。
    return -1;
}

SR_DEVICE inline void blend_gaussian(const Projected &p, const Vec2 &center,
                                    Vec3 &accumulated, float &transmittance)
{
    if(p.opacity == 0.0f) return;
    const float alpha = pixel_alpha(p, center);
    if(alpha == 0.0f) return;
    // TODO 用当前透射率累加该高斯颜色，再更新剩余透射率。
}

SR_DEVICE inline void blend_in_input_order(const Projected *projected, int count, const Vec2 &center,
                                           Vec3 &accumulated, float &transmittance)
{
    // TODO 按输入数组顺序访问所有候选，并复用 blend_gaussian。
}
