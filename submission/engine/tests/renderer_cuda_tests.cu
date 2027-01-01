#include "cuda_check.h"
#include "render_pipeline.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
void require(bool condition, const char *message)
{
    if(!condition) throw std::runtime_error(message);
}

Camera test_camera()
{
    Camera camera;
    camera.width = 33;
    camera.height = 17;
    camera.fx = 32.0f;
    camera.fy = 32.0f;
    camera.cx = 16.5f;
    camera.cy = 8.5f;
    camera.viewmat[0] = 1.0f;
    camera.viewmat[5] = 1.0f;
    camera.viewmat[10] = 1.0f;
    camera.viewmat[15] = 1.0f;
    camera.background = Vec3(0.02f, 0.03f, 0.04f);
    return camera;
}

Gaussian test_gaussian(float depth, const Vec3 &color)
{
    Gaussian gaussian;
    gaussian.position = Vec3(0.0f, 0.0f, depth);
    gaussian.scale = Vec3(0.12f, 0.12f, 0.12f);
    gaussian.quat = Vec4(1.0f, 0.0f, 0.0f, 0.0f);
    gaussian.opacity = 0.9f;
    gaussian.color = color;
    return gaussian;
}

Vec3 reference_pixel(const std::vector<Gaussian> &gaussians, const Camera &camera, int x, int y)
{
    std::vector<std::size_t> order(gaussians.size());
    for(std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return gaussians[a].position.z < gaussians[b].position.z;
    });

    const float sample_x = static_cast<float>(x) + 0.5f;
    const float sample_y = static_cast<float>(y) + 0.5f;
    Vec3 accumulated;
    float transmittance = 1.0f;
    for(std::size_t i = 0; i < order.size(); ++i)
    {
        if(transmittance <= 1.0f / 255.0f) break;
        const Gaussian &g = gaussians[order[i]];
        const float depth = g.position.z;
        if(depth < 0.2f || depth > 100.0f) continue;

        const float inv_depth = 1.0f / depth;
        const float inv_depth2 = inv_depth * inv_depth;
        const float cov_xx = camera.fx * camera.fx *
            (g.scale.x * g.scale.x * inv_depth2 +
             g.position.x * g.position.x * g.scale.z * g.scale.z * inv_depth2 * inv_depth2);
        const float cov_yy = camera.fy * camera.fy *
            (g.scale.y * g.scale.y * inv_depth2 +
             g.position.y * g.position.y * g.scale.z * g.scale.z * inv_depth2 * inv_depth2);
        const float cov_xy = camera.fx * camera.fy * g.position.x * g.position.y *
            g.scale.z * g.scale.z * inv_depth2 * inv_depth2;
        const float det_orig = cov_xx * cov_yy - cov_xy * cov_xy;
        const float blur_xx = cov_xx + 0.3f;
        const float blur_yy = cov_yy + 0.3f;
        const float det_blur = blur_xx * blur_yy - cov_xy * cov_xy;
        if(det_blur <= 0.0f) continue;

        const float opacity = (std::min)(0.99f, g.opacity *
            std::sqrt((std::max)(0.005f * 0.005f, (std::max)(0.0f, det_orig) / det_blur)));
        if(opacity < 1.0f / 255.0f) continue;

        const float mean_x = camera.fx * g.position.x * inv_depth + camera.cx;
        const float mean_y = camera.fy * g.position.y * inv_depth + camera.cy;
        const float dx = mean_x - sample_x;
        const float dy = mean_y - sample_y;
        const float conic_x = blur_yy / det_blur;
        const float conic_y = -cov_xy / det_blur;
        const float conic_z = blur_xx / det_blur;
        const float sigma = 0.5f * (conic_x * dx * dx + conic_z * dy * dy) +
                            conic_y * dx * dy;
        float alpha = opacity * std::exp(-sigma);
        if(sigma < 0.0f || alpha < 1.0f / 255.0f) alpha = 0.0f;
        accumulated = accumulated + g.color * (alpha * transmittance);
        transmittance *= 1.0f - alpha;
    }
    return accumulated + camera.background * transmittance;
}

void require_matches_reference(const std::vector<Gaussian> &gaussians, const Camera &camera,
                               const std::vector<Vec3> &image)
{
    constexpr float tolerance = 0.005f;
    for(uint32_t y = 0; y < camera.height; ++y)
    {
        for(uint32_t x = 0; x < camera.width; ++x)
        {
            const Vec3 expected = reference_pixel(gaussians, camera, static_cast<int>(x), static_cast<int>(y));
            const Vec3 actual = image[static_cast<std::size_t>(y) * camera.width + x];
            require(std::fabs(actual.x - expected.x) < tolerance &&
                        std::fabs(actual.y - expected.y) < tolerance &&
                        std::fabs(actual.z - expected.z) < tolerance,
                    "GPU image differs from the CPU reference renderer.");
        }
    }
}

void test_empty_scene()
{
    RenderPipeline pipeline({});
    const Camera camera = test_camera();
    pipeline.render(camera);

    const std::vector<Vec3> &image = pipeline.image();
    require(image.size() == static_cast<std::size_t>(camera.width) * camera.height,
            "Empty scene returned an image with the wrong dimensions.");
    for(const Vec3 &pixel : image)
    {
        require(std::fabs(pixel.x - camera.background.x) < 1e-6f &&
                    std::fabs(pixel.y - camera.background.y) < 1e-6f &&
                    std::fabs(pixel.z - camera.background.z) < 1e-6f,
                "Empty scene did not preserve the configured background.");
    }
}

void test_depth_order_and_edge_tiles()
{
    std::vector<Gaussian> gaussians;
    gaussians.push_back(test_gaussian(3.0f, Vec3(0.0f, 0.0f, 1.0f)));
    gaussians.push_back(test_gaussian(2.0f, Vec3(1.0f, 0.0f, 0.0f)));

    RenderPipeline pipeline(gaussians);
    const Camera camera = test_camera();
    pipeline.render(camera);

    const Vec3 center = pipeline.image()[static_cast<std::size_t>(8) * camera.width + 16];
    require(std::isfinite(center.x) && std::isfinite(center.y) && std::isfinite(center.z),
            "Overlapping Gaussians produced a non-finite pixel.");
    require(center.x > center.z,
            "The nearer red Gaussian was not composited before the farther blue Gaussian.");
    require(pipeline.image().size() == static_cast<std::size_t>(camera.width) * camera.height,
            "Non-tile-aligned dimensions returned an image with the wrong size.");
    require_matches_reference(gaussians, camera, pipeline.image());
}

void test_zero_intersections()
{
    RenderPipeline pipeline({test_gaussian(-1.0f, Vec3(1.0f, 0.0f, 0.0f))});
    const Camera camera = test_camera();
    pipeline.render(camera);

    for(const Vec3 &pixel : pipeline.image())
    {
        require(std::fabs(pixel.x - camera.background.x) < 1e-6f &&
                    std::fabs(pixel.y - camera.background.y) < 1e-6f &&
                    std::fabs(pixel.z - camera.background.z) < 1e-6f,
                "A scene with no visible Gaussians did not preserve the background.");
    }
    require_matches_reference(
        std::vector<Gaussian>{test_gaussian(-1.0f, Vec3(1.0f, 0.0f, 0.0f))},
        camera, pipeline.image());
}

void test_large_footprint_overlapping_viewport()
{
    Gaussian gaussian = test_gaussian(2.0f, Vec3(0.0f, 1.0f, 0.0f));
    gaussian.position.x = -2.90625f;
    gaussian.scale.x = 2.0f;
    RenderPipeline pipeline({gaussian});
    const Camera camera = test_camera();
    pipeline.render(camera);

    const Vec3 left_edge = pipeline.image()[static_cast<std::size_t>(8) * camera.width];
    require(left_edge.y > camera.background.y + 0.1f,
            "A large Gaussian centered outside the viewport was incorrectly culled.");
    require_matches_reference(std::vector<Gaussian>{gaussian}, camera, pipeline.image());
}
} // namespace

int main()
{
    try
    {
        int device_count = 0;
        CHECK_CUDA(cudaGetDeviceCount(&device_count));
        require(device_count > 0, "CUDA renderer tests require an available CUDA device.");

        test_empty_scene();
        test_depth_order_and_edge_tiles();
        test_zero_intersections();
        test_large_footprint_overlapping_viewport();
        std::cout << "CUDA renderer tests passed.\n";
        return 0;
    }
    catch(const std::exception &error)
    {
        std::cerr << "CUDA renderer tests failed: " << error.what() << '\n';
        return 1;
    }
}
