#pragma once

#include "simple_types.h"

#include <string>
#include <vector>

struct RenderConfig
{
    std::string mode         = "ppm";
    std::string output_ppm   = "render_l1.ppm";
    std::string window_title = "3DGS Level 1 Viewer";

    std::vector<Gaussian> gaussians;
    Camera camera;

    float orbit_target[3] = {0.35f, -0.18f, 2.0f};
    bool has_orbit_target = false;
};

RenderConfig default_render_config();
RenderConfig load_render_config(const std::string &json_path);
