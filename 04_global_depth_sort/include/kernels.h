#pragma once

#include "simple_types.h"

void launch_projection(const Gaussian *d_gaussians, const Camera &camera, Projected *d_projected,
                       float *d_depth_keys, int *d_ids, int count);
void launch_rasterize(const Projected *d_projected, const int *d_sorted_ids, int count, const Camera &camera, Vec3 *d_render);
