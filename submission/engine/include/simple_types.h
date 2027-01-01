#pragma once

#include <cstdint>

#if defined(__CUDACC__) && !defined(__INTELLISENSE__)
#    define SR_HOST_DEVICE __host__ __device__
#    define SR_DEVICE      __device__
#    define SR_FORCEINLINE __forceinline__
#else
#    define SR_HOST_DEVICE
#    define SR_DEVICE
#    define SR_FORCEINLINE inline
#endif

struct Vec2
{
    float x, y;

    SR_HOST_DEVICE Vec2() : x(0.0f), y(0.0f) {}
    SR_HOST_DEVICE Vec2(float x_, float y_) : x(x_), y(y_) {}
};

struct Vec3
{
    float x, y, z;

    SR_HOST_DEVICE Vec3() : x(0.0f), y(0.0f), z(0.0f) {}
    SR_HOST_DEVICE Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    SR_HOST_DEVICE float &operator[](int i) { return (&x)[i]; }
    SR_HOST_DEVICE const float &operator[](int i) const { return (&x)[i]; }
};

struct Vec4
{
    float w, x, y, z;

    SR_HOST_DEVICE Vec4() : w(0.0f), x(0.0f), y(0.0f), z(0.0f) {}
    SR_HOST_DEVICE Vec4(float w_, float x_, float y_, float z_) : w(w_), x(x_), y(y_), z(z_) {}

    SR_HOST_DEVICE float &operator[](int i) { return (&w)[i]; }
    SR_HOST_DEVICE const float &operator[](int i) const { return (&w)[i]; }
};

SR_HOST_DEVICE inline Vec3 operator+(const Vec3 &a, const Vec3 &b)
{
    return Vec3(a.x + b.x, a.y + b.y, a.z + b.z);
}

SR_HOST_DEVICE inline Vec3 operator*(const Vec3 &a, float s)
{
    return Vec3(a.x * s, a.y * s, a.z * s);
}

SR_HOST_DEVICE inline Vec3 operator*(float s, const Vec3 &a)
{
    return a * s;
}

constexpr int kSHRestCount = 15;

struct Gaussian
{
    Vec3 position;
    Vec3 scale;
    Vec4 quat; // [w, x, y, z]
    float opacity = 0.0f;
    Vec3 color;
    bool has_sh_rest = false;
    Vec3 sh_rest[kSHRestCount];
};

struct Camera
{
    uint32_t width  = 0;
    uint32_t height = 0;
    float fx        = 0.0f;
    float fy        = 0.0f;
    float cx        = 0.0f;
    float cy        = 0.0f;
    float viewmat[16] = {0.0f}; // row-major world-to-camera
    Vec3 background;
};

struct Projected
{
    Vec2 mean;
    float depth = 0.0f;
    float radius_x = 0.0f;
    float radius_y = 0.0f;
    Vec3 color;
    float conic_x = 0.0f;
    float conic_y = 0.0f;
    float conic_z = 0.0f;
    float opacity = 0.0f;
};

struct TileRange
{
    int begin;
    int end;
};
