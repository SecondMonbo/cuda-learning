#pragma once

#include "simple_types.h"

#include <cuda_runtime.h>

constexpr int kBlockDimX        = 16;
constexpr int kBlockDimY        = 16;
constexpr float kAlphaThreshold = 1.0f / 255.0f;
constexpr float kMaxAlpha       = 0.99f;

struct Mat2
{
    float m[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    SR_DEVICE float &operator()(int r, int c) { return m[r][c]; }
};

struct Mat3
{
    float m[3][3] = {{0.0f}};
    SR_DEVICE float &operator()(int r, int c) { return m[r][c]; }
    SR_DEVICE const float &operator()(int r, int c) const { return m[r][c]; }
};

struct Mat2x3
{
    float m[2][3] = {{0.0f}};
    SR_DEVICE float &operator()(int r, int c) { return m[r][c]; }
};

SR_DEVICE SR_FORCEINLINE Mat3 mat_mul(const Mat3 &a, const Mat3 &b)
{
    Mat3 out;
    for(int r = 0; r < 3; ++r)
        for(int c = 0; c < 3; ++c)
            out(r, c) = a(r, 0) * b(0, c) + a(r, 1) * b(1, c) + a(r, 2) * b(2, c);
    return out;
}

SR_DEVICE SR_FORCEINLINE Mat3 mat_transpose(const Mat3 &a)
{
    Mat3 out;
    for(int r = 0; r < 3; ++r)
        for(int c = 0; c < 3; ++c)
            out(r, c) = a(c, r);
    return out;
}

SR_DEVICE SR_FORCEINLINE Vec3 mat_mul(const Mat3 &a, const Vec3 &v)
{
    return Vec3(a(0, 0) * v.x + a(0, 1) * v.y + a(0, 2) * v.z,
                a(1, 0) * v.x + a(1, 1) * v.y + a(1, 2) * v.z,
                a(2, 0) * v.x + a(2, 1) * v.y + a(2, 2) * v.z);
}

SR_DEVICE SR_FORCEINLINE Mat3 cov_from_quat_scale(const Vec4 &quat, const Vec3 &scale)
{
    const float inv_n = rsqrtf(fmaxf(quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z, 1e-12f));
    const float w = quat.w * inv_n, x = quat.x * inv_n, y = quat.y * inv_n, z = quat.z * inv_n;
    Mat3 M;
    M(0, 0) = (1.0f - 2.0f * (y * y + z * z)) * scale.x; M(0, 1) = (2.0f * (x * y - w * z)) * scale.y;        M(0, 2) = (2.0f * (x * z + w * y)) * scale.z;
    M(1, 0) = (2.0f * (x * y + w * z)) * scale.x;        M(1, 1) = (1.0f - 2.0f * (x * x + z * z)) * scale.y; M(1, 2) = (2.0f * (y * z - w * x)) * scale.z;
    M(2, 0) = (2.0f * (x * z - w * y)) * scale.x;        M(2, 1) = (2.0f * (y * z + w * x)) * scale.y;        M(2, 2) = (1.0f - 2.0f * (x * x + y * y)) * scale.z;
    return mat_mul(M, mat_transpose(M));
}
