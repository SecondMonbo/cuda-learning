#pragma once

#include "math.cuh"

SR_DEVICE inline Vec3 evaluate_color(const Gaussian &g, const Mat3 &world_to_camera, const Vec3 &mean_camera)
{
    if(!g.has_sh_rest) return g.color;

    // Rotate the camera-to-Gaussian vector into the world-space SH basis.
    const Vec3 direction = mat_mul(mat_transpose(world_to_camera), mean_camera);
    const float length_squared = direction.x * direction.x + direction.y * direction.y + direction.z * direction.z;
    const Vec3 unit = direction * rsqrtf(length_squared);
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

    Vec3 rgb = g.color;
    for(int i = 0; i < kSHRestCount; ++i) rgb = rgb + g.sh_rest[i] * basis[i];
    return Vec3(fminf(1.0f, fmaxf(0.0f, rgb.x)),
                fminf(1.0f, fmaxf(0.0f, rgb.y)),
                fminf(1.0f, fmaxf(0.0f, rgb.z)));
}

