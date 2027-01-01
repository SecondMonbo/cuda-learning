#pragma once

#include "math.cuh"

struct ProjectionView
{
    Mat3 rotation;
    Vec3 mean;
    float variance_x;
    float variance_y;
};

SR_DEVICE inline bool project_geometry(const Gaussian &g, const Camera &camera,
                                       float eps2d, float near_plane, float far_plane,
                                       Projected &out, ProjectionView &view)
{
    out = Projected{};

    Mat3 R_cam;
    for(int r = 0; r < 3; ++r)
        for(int c = 0; c < 3; ++c)
            R_cam(r, c) = camera.viewmat[r * 4 + c];
    const Vec3 t_cam(camera.viewmat[3], camera.viewmat[7], camera.viewmat[11]);

    const Vec3 mean_c = mat_mul(R_cam, g.position) + t_cam;
    if(!isfinite(mean_c.z) || mean_c.z < near_plane || mean_c.z > far_plane) return false;

    const Mat3 cov_c   = mat_mul(mat_mul(R_cam, cov_from_quat_scale(g.quat, g.scale)), mat_transpose(R_cam));
    const float rz     = 1.0f / mean_c.z;
    const float rz2    = rz * rz;
    Mat2x3 J;
    J(0, 0) = camera.fx * rz; J(0, 2) = -camera.fx * mean_c.x * rz2;
    J(1, 1) = camera.fy * rz; J(1, 2) = -camera.fy * mean_c.y * rz2;

    Mat2 cov2d;
    for(int r = 0; r < 2; ++r)
        for(int c = 0; c < 2; ++c)
        {
            float s = 0.0f;
            for(int k = 0; k < 3; ++k)
                for(int l = 0; l < 3; ++l) s += J(r, k) * cov_c(k, l) * J(c, l);
            cov2d(r, c) = s;
        }
    const Vec2 mean2d(camera.fx * mean_c.x * rz + camera.cx, camera.fy * mean_c.y * rz + camera.cy);

    const float det_orig = cov2d(0, 0) * cov2d(1, 1) - cov2d(0, 1) * cov2d(1, 0);
    cov2d(0, 0) += eps2d;
    cov2d(1, 1) += eps2d;
    const float det_blur = cov2d(0, 0) * cov2d(1, 1) - cov2d(0, 1) * cov2d(1, 0);
    if(det_blur <= 0.0f) return false;

    const float compensation = sqrtf(fmaxf(0.005f * 0.005f, fmaxf(0.0f, det_orig) / det_blur));
    const float opacity      = g.opacity * compensation;
    if(opacity < kAlphaThreshold) return false;

    out.mean    = mean2d;
    out.conic_x = cov2d(1, 1) / det_blur;
    out.conic_y = -cov2d(0, 1) / det_blur;
    out.conic_z = cov2d(0, 0) / det_blur;
    out.opacity = fminf(kMaxAlpha, opacity);
    view = {R_cam, mean_c, cov2d(0, 0), cov2d(1, 1)};
    return true;
}
