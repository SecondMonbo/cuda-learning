#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct ViewerInit
{
    uint32_t width  = 513;
    uint32_t height = 385;
    float viewmat[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 1.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    float target[3]        = {0.35f, -0.18f, 2.0f};
    bool use_custom_target = false;
    std::string title           = "3DGS Single Gaussian Viewer";
    std::string screenshot_path = "viewer_screenshot.ppm";
};

using RenderRgbCallback = std::function<void(const float viewmat[16], std::vector<float> &out_rgb)>;

void run_realtime_viewer(const ViewerInit &init, const RenderRgbCallback &render_cb);
