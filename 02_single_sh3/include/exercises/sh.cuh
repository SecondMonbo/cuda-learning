#pragma once

#include "math.cuh"

SR_DEVICE inline Vec3 evaluate_color(const Gaussian &g, const Mat3 &world_to_camera, const Vec3 &mean_camera)
{
    if(!g.has_sh_rest) return g.color;

    // TODO 将相机坐标下的中心方向变换到世界坐标，并归一化。
    const Vec3 unit;
    const float x = unit.x, y = unit.y, z = unit.z;
    const float xx = x * x, yy = y * y, zz = z * z;

    // Real SH in degree/order sequence, omitting the DC term already stored in color.
    const float basis[kSHRestCount] = {
        -0.4886025119f * y, 0.4886025119f * z, -0.4886025119f * x,
        1.0925484306f * x * y, -1.0925484306f * y * z,
        0.3153915653f * (3.0f * zz - 1.0f), -1.0925484306f * x * z,
        0.5462742153f * (xx - yy),
        -0.5900435899f * y * (3.0f * xx - yy), 2.8906114426f * x * y * z,
        -0.4570457995f * y * (5.0f * zz - 1.0f), 0.3731763326f * z * (5.0f * zz - 3.0f),
        -0.4570457995f * x * (5.0f * zz - 1.0f), 1.4453057213f * z * (xx - yy),
        -0.5900435899f * x * (xx - 3.0f * yy)
    };

    // TODO 将 15 个基函数值与各自的 RGB 系数加权，累加到 g.color，再将结果限制在 [0, 1]。
    return g.color;
}
