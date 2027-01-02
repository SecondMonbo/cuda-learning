#include "image.h"
#include "realtime_viewer.h"
#include "render_pipeline.h"
#include "scene_config.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
bool file_exists(const std::string &path)
{
    std::ifstream in(path.c_str(), std::ios::binary);
    return static_cast<bool>(in);
}

std::string resolve_default_config(const char *argv0)
{
    if(file_exists("config.json")) return "config.json";
    if(argv0)
    {
        const std::string exe(argv0);
        const std::size_t slash = exe.find_last_of("/\\");
        if(slash != std::string::npos)
        {
            const std::string beside_exe = exe.substr(0, slash + 1) + "config.json";
            if(file_exists(beside_exe)) return beside_exe;
        }
    }
    return "";
}
} // namespace

int main(int argc, char **argv)
{
    std::string config_path;
    bool has_explicit_config = false;
    std::string out_override;
    std::string mode_override;
    const char *usage = "simple_renderer [--config PATH] [--out PATH] [--ppm | --viewer | --benchmark]";

    for(int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if(arg == "--config")
        {
            if(i + 1 >= argc || argv[i + 1][0] == '\0')
            {
                std::cerr << "Missing path after --config\n" << usage << '\n';
                return 2;
            }
            config_path         = argv[++i];
            has_explicit_config = true;
        }
        else if(arg == "--out")
        {
            if(i + 1 >= argc || argv[i + 1][0] == '\0')
            {
                std::cerr << "Missing path after --out\n" << usage << '\n';
                return 2;
            }
            out_override = argv[++i];
        }
        else if(arg == "--viewer")
        {
            if(!mode_override.empty())
            {
                std::cerr << "Choose only one render mode.\n" << usage << '\n';
                return 2;
            }
            mode_override = "viewer";
        }
        else if(arg == "--ppm")
        {
            if(!mode_override.empty())
            {
                std::cerr << "Choose only one render mode.\n" << usage << '\n';
                return 2;
            }
            mode_override = "ppm";
        }
        else if(arg == "--benchmark")
        {
            if(!mode_override.empty())
            {
                std::cerr << "Choose only one render mode.\n" << usage << '\n';
                return 2;
            }
            mode_override = "benchmark";
        }
        else if(arg == "--help")
        {
            std::cout << usage << '\n';
            return 0;
        }
        else
        {
            std::cerr << "Unknown argument: " << arg << '\n' << usage << '\n';
            return 2;
        }
    }

    try
    {
        RenderConfig cfg;
        if(has_explicit_config)
        {
            cfg = load_render_config(config_path);
        }
        else
        {
            const std::string found = resolve_default_config(argc > 0 ? argv[0] : nullptr);
            cfg                     = found.empty() ? default_render_config() : load_render_config(found);
        }

        if(!out_override.empty())  cfg.output_ppm = out_override;
        if(!mode_override.empty()) cfg.mode       = mode_override;

        RenderPipeline pipeline(cfg.gaussians);
        if(cfg.mode == "benchmark")
        {
            for(int i = 0; i < 10; ++i) pipeline.render(cfg.camera);
            std::vector<float> projection, preparation, rasterize, total;
            for(int i = 0; i < 30; ++i)
            {
                FrameTimings timing;
                pipeline.render(cfg.camera, &timing);
                projection.push_back(timing.projection_ms);
                preparation.push_back(timing.preparation_ms);
                rasterize.push_back(timing.rasterize_ms);
                total.push_back(timing.pipeline_ms);
            }
            const auto median = [](std::vector<float> samples) {
                std::sort(samples.begin(), samples.end());
                return (samples[14] + samples[15]) * 0.5f;
            };
            std::cout << "Median pipeline ms (30 frames): projection=" << median(projection)
                      << " preparation=" << median(preparation)
                      << " rasterize=" << median(rasterize) << " total=" << median(total) << '\n';
        }
        else if(cfg.mode == "ppm")
        {
            pipeline.render(cfg.camera);
            if(!write_ppm(cfg.output_ppm, pipeline.image(), cfg.camera.width, cfg.camera.height))
            {
                throw std::runtime_error("Failed to write " + cfg.output_ppm);
            }
            std::cout << "Wrote " << cfg.output_ppm << " (" << cfg.camera.width << " x " << cfg.camera.height
                      << ", gaussians=" << pipeline.gaussian_count() << ")\n";
        }
        else if(cfg.mode == "viewer")
        {
            ViewerInit vinit;
            vinit.width  = cfg.camera.width;
            vinit.height = cfg.camera.height;
            for(int i = 0; i < 16; ++i) vinit.viewmat[i] = cfg.camera.viewmat[i];
            for(int i = 0; i < 3; ++i)  vinit.target[i]  = cfg.orbit_target[i];
            vinit.use_custom_target = cfg.has_orbit_target;
            vinit.title             = cfg.window_title;
            vinit.screenshot_path   = cfg.output_ppm;

            run_realtime_viewer(vinit, [&](const float viewmat[16], std::vector<float> &out_rgb) {
                for(int i = 0; i < 16; ++i) cfg.camera.viewmat[i] = viewmat[i];
                pipeline.render(cfg.camera);
                const std::vector<Vec3> &img = pipeline.image();
                out_rgb.resize(img.size() * 3);
                for(std::size_t i = 0; i < img.size(); ++i)
                {
                    out_rgb[i * 3 + 0] = img[i].x;
                    out_rgb[i * 3 + 1] = img[i].y;
                    out_rgb[i * 3 + 2] = img[i].z;
                }
            });
        }
        else
        {
            throw std::runtime_error("Unknown mode (expected 'ppm', 'viewer', or 'benchmark'): " + cfg.mode);
        }
        return 0;
    }
    catch(const std::exception &e)
    {
        std::cerr << "Renderer error: " << e.what() << "\n";
        return 1;
    }
}
