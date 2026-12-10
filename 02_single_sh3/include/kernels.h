#pragma once

#include "simple_types.h"

void launch_projection(const Gaussian &gaussian, const Camera &camera, Projected *d_projected);
void launch_rasterize(const Projected *d_projected, const Camera &camera, Vec3 *d_render);
