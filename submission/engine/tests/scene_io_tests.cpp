#include "json_reader.h"
#include "scene.h"
#include "scene_config.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void require(bool condition, const char *message)
{
    if(!condition) throw std::runtime_error(message);
}

std::string temporary_path()
{
    char path[L_tmpnam];
    if(std::tmpnam(path) == nullptr)
        throw std::runtime_error("Unable to create a temporary path for scene tests.");
    return std::string(path) + ".splat";
}

void write_splat(const std::string &path, bool append_trailing_byte)
{
    std::ofstream out(path.c_str(), std::ios::binary);
    if(!out) throw std::runtime_error("Unable to create the temporary .splat test file.");

    const float position_scale[6] = {1.0f, -2.0f, 3.0f, 0.1f, 0.2f, 0.3f};
    const unsigned char color_opacity_quaternion[8] = {
        64, 128, 255, 192, 128, 128, 128, 255
    };
    out.write(reinterpret_cast<const char *>(position_scale), sizeof(position_scale));
    out.write(reinterpret_cast<const char *>(color_opacity_quaternion),
              sizeof(color_opacity_quaternion));
    if(append_trailing_byte) out.put('\0');
    if(!out) throw std::runtime_error("Failed to write the temporary .splat test file.");
}

void test_splat_loader()
{
    const std::string path = temporary_path();
    try
    {
        write_splat(path, false);
        std::vector<Gaussian> gaussians;
        require(load_splat_file(path, gaussians), "Valid .splat input was rejected.");
        require(gaussians.size() == 1, "The .splat loader returned the wrong Gaussian count.");

        const Gaussian &g = gaussians[0];
        require(std::fabs(g.position.x - 1.0f) < 1e-6f &&
                    std::fabs(g.position.y + 2.0f) < 1e-6f &&
                    std::fabs(g.position.z - 3.0f) < 1e-6f,
                "The .splat position was decoded incorrectly.");
        require(std::fabs(g.scale.x - 0.1f) < 1e-6f &&
                    std::fabs(g.scale.y - 0.2f) < 1e-6f &&
                    std::fabs(g.scale.z - 0.3f) < 1e-6f,
                "The .splat scale was decoded incorrectly.");
        require(std::fabs(g.color.x - 64.0f / 255.0f) < 1e-6f &&
                    std::fabs(g.opacity - 192.0f / 255.0f) < 1e-6f,
                "The .splat color or opacity was decoded incorrectly.");
        const float quaternion_length = std::sqrt(
            g.quat.w * g.quat.w + g.quat.x * g.quat.x +
            g.quat.y * g.quat.y + g.quat.z * g.quat.z);
        require(std::fabs(quaternion_length - 1.0f) < 1e-6f,
                "The .splat quaternion was not normalized.");

        write_splat(path, true);
        require(!load_splat_file(path, gaussians),
                "A .splat file with a partial record was accepted.");
    }
    catch(...)
    {
        std::remove(path.c_str());
        throw;
    }
    std::remove(path.c_str());
}

void test_external_splat(const std::string &path)
{
    std::vector<Gaussian> gaussians;
    require(load_splat_file(path, gaussians), "The supplied .splat file could not be loaded.");
    require(!gaussians.empty(), "The supplied .splat file contains no Gaussians.");
    for(std::size_t i = 0; i < gaussians.size(); ++i)
    {
        const Gaussian &g = gaussians[i];
        require(std::isfinite(g.position.x) && std::isfinite(g.position.y) &&
                    std::isfinite(g.position.z) && std::isfinite(g.scale.x) &&
                    std::isfinite(g.scale.y) && std::isfinite(g.scale.z) &&
                    std::isfinite(g.opacity) && g.opacity >= 0.0f && g.opacity <= 1.0f,
                "The supplied .splat file contains invalid values.");
    }
    std::cout << "Loaded " << gaussians.size() << " Gaussians from " << path << ".\n";
}

void test_render_config(const std::string &path)
{
    const RenderConfig config = load_render_config(path);
    require(config.mode == "ppm", "The sample scene config does not select PPM output.");
    require(config.camera.width == 640 && config.camera.height == 427,
            "The sample scene config did not preserve the requested resolution.");
    require(!config.gaussians.empty(), "The sample scene config did not load its scene data.");
}

void test_auto_camera_with_coincident_gaussians()
{
    std::vector<Gaussian> gaussians(2);
    for(Gaussian &gaussian : gaussians)
    {
        gaussian.position = Vec3(1.0f, -2.0f, 3.0f);
        gaussian.scale = Vec3(0.1f, 0.1f, 0.1f);
    }

    const Camera small_camera = make_auto_camera(gaussians, Vec3(), 640, 427);
    const float small_depth = -gaussians[0].position.z + small_camera.viewmat[11];
    require(small_depth > 0.2f,
    "Auto camera placed coincident Gaussians behind the near plane.");

    for(Gaussian &gaussian : gaussians)
        gaussian.scale = Vec3(1.0f, 1.0f, 1.0f);
    const Camera large_camera = make_auto_camera(gaussians, Vec3(), 640, 427);
    const float large_depth = -gaussians[0].position.z + large_camera.viewmat[11];
    require(large_depth > small_depth,
    "Auto camera did not account for Gaussian scale when framing the scene.");
}

void test_json_parser()
{
    const JsonValue root = parse_json_string(
        "{\"mode\":\"ppm\",\"camera\":{\"width\":32,\"height\":16},\"enabled\":true}");
    require(root.type == JsonValue::kObject, "A valid JSON object was not parsed.");
    require(json_read_string(root.find("mode"), "mode", "") == "ppm",
            "A JSON string field was decoded incorrectly.");
    require(root.find("enabled") && root.find("enabled")->bool_val,
            "A JSON boolean field was decoded incorrectly.");

    const JsonValue escaped = parse_json_string(
        R"({"value":"quote: \" slash: \/ backslash: \\ snowman: \u2603 face: \uD83D\uDE00"})");
    require(escaped.find("value") &&
                escaped.find("value")->str_val ==
                    "quote: \" slash: / backslash: \\ snowman: \xe2\x98\x83 face: \xf0\x9f\x98\x80",
            "JSON escaped characters or Unicode surrogate pairs were decoded incorrectly.");

    bool rejected_invalid_escape = false;
    try
    {
        parse_json_string(R"("\q")");
    }
    catch(const std::runtime_error &)
    {
        rejected_invalid_escape = true;
    }
    require(rejected_invalid_escape, "An invalid JSON string escape was accepted.");

    bool rejected_fractional_dimension = false;
    try
    {
        const JsonValue fractional = parse_json_string("1.5");
        json_read_u32(&fractional, "width", 1);
    }
    catch(const std::runtime_error &)
    {
        rejected_fractional_dimension = true;
    }
    require(rejected_fractional_dimension, "A fractional camera dimension was accepted.");

    bool rejected_overflowing_float = false;
    try
    {
        const JsonValue oversized = parse_json_string("1e100");
        json_read_float(&oversized, "fx", 1.0f);
    }
    catch(const std::runtime_error &)
    {
        rejected_overflowing_float = true;
    }
    require(rejected_overflowing_float, "A JSON number outside the float range was accepted.");
}
} // namespace

int main(int argc, char **argv)
{
    try
    {
        test_splat_loader();
        test_json_parser();
        test_auto_camera_with_coincident_gaussians();
        if(argc > 1) test_external_splat(argv[1]);
        if(argc > 2) test_render_config(argv[2]);
        std::cout << "Scene I/O tests passed.\n";
        return 0;
    }
    catch(const std::exception &error)
    {
        std::cerr << "Scene I/O tests failed: " << error.what() << '\n';
        return 1;
    }
}
