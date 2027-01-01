#include "scene_config.h"

#include "json_reader.h"
#include "scene.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace
{
bool is_absolute_path(const std::string &p)
{
    if(p.empty()) return false;
    if(p[0] == '/' || p[0] == '\\') return true;
    return p.size() >= 2 && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':';
}

std::string resolve_relative_to_config(const std::string &config_path, const std::string &target_path)
{
    if(target_path.empty() || is_absolute_path(target_path)) return target_path;
    const std::size_t slash = config_path.find_last_of("/\\");
    if(slash == std::string::npos) return target_path;
    return config_path.substr(0, slash + 1) + target_path;
}

void compute_bbox_center(const std::vector<Gaussian> &gaussians, float center[3])
{
    if(gaussians.empty())
    {
        center[0] = center[1] = center[2] = 0.0f;
        return;
    }
    const Vec3 &f = gaussians[0].position;
    float lo[3] = {f.x, f.y, f.z};
    float hi[3] = {f.x, f.y, f.z};
    for(std::size_t i = 0; i < gaussians.size(); ++i)
    {
        const Vec3 &p = gaussians[i].position;
        lo[0] = (std::min)(lo[0], p.x); lo[1] = (std::min)(lo[1], p.y); lo[2] = (std::min)(lo[2], p.z);
        hi[0] = (std::max)(hi[0], p.x); hi[1] = (std::max)(hi[1], p.y); hi[2] = (std::max)(hi[2], p.z);
    }
    for(int k = 0; k < 3; ++k) center[k] = 0.5f * (lo[k] + hi[k]);
}
} // namespace

RenderConfig default_render_config()
{
    RenderConfig cfg;
    Gaussian g;
    g.position = Vec3(0.35f, -0.18f, 2.0f);
    g.scale    = Vec3(0.34f, 0.16f, 0.12f);
    g.quat     = Vec4(0.965925826f, 0.0f, 0.0f, 0.258819045f);
    g.opacity  = 0.9f;
    g.color    = Vec3(0.95135167f, 0.5f, 0.16148625f);
    cfg.gaussians.push_back(g);

    cfg.camera.width      = 513;
    cfg.camera.height     = 385;
    cfg.camera.fx         = 440.0f;
    cfg.camera.fy         = 420.0f;
    cfg.camera.cx         = 0.5f * static_cast<float>(cfg.camera.width);
    cfg.camera.cy         = 0.5f * static_cast<float>(cfg.camera.height);
    cfg.camera.viewmat[0] = cfg.camera.viewmat[5] = cfg.camera.viewmat[10] = cfg.camera.viewmat[15] = 1.0f;
    cfg.camera.viewmat[11] = 1.0f;
    cfg.camera.background  = Vec3(0.04f, 0.06f, 0.10f);

    cfg.orbit_target[0] = g.position.x;
    cfg.orbit_target[1] = g.position.y;
    cfg.orbit_target[2] = g.position.z;
    return cfg;
}

RenderConfig load_render_config(const std::string &json_path)
{
    const JsonValue root = parse_json_file(json_path);
    if(root.type != JsonValue::kObject)
    {
        throw std::runtime_error("JSON config root must be an object: " + json_path);
    }

    RenderConfig cfg = default_render_config();
    cfg.mode         = json_read_string(root.find("mode"), "mode", cfg.mode);
    cfg.output_ppm   = json_read_string(root.find("output_ppm"), "output_ppm", cfg.output_ppm);
    cfg.window_title = json_read_string(root.find("window_title"), "window_title", cfg.window_title);

    // 1. 解析高斯源数据：支持顶层 gaussian_file / scene_file / splat_file / gaussian.file 外部路径，以及内联 gaussian/gaussians 参数.
    std::string gaussian_file;
    if(const JsonValue *gf = root.find("gaussian_file"))
    {
        gaussian_file = json_read_string(gf, "gaussian_file", "");
    }
    else if(const JsonValue *sf = root.find("scene_file"))
    {
        gaussian_file = json_read_string(sf, "scene_file", "");
    }
    else if(const JsonValue *spf = root.find("splat_file"))
    {
        gaussian_file = json_read_string(spf, "splat_file", "");
    }
    else if(const JsonValue *gobj = root.find("gaussian"))
    {
        if(const JsonValue *inner_f = gobj->find("file"))
        {
            gaussian_file = json_read_string(inner_f, "gaussian.file", "");
        }
    }

    Vec3 file_bg;
    bool has_file_bg = false;
    if(!gaussian_file.empty())
    {
        load_gaussians_from_file(resolve_relative_to_config(json_path, gaussian_file),
                                 cfg.gaussians, &file_bg, &has_file_bg);
    }
    if(root.find("gaussian") || root.find("gaussians"))
    {
        apply_gaussians_json(root, cfg.gaussians);
    }

    // 2. 解析相机参数：支持 camera_file / camera.file 外部路径（.bin 或 cameras.json），以及 auto 自动对齐相机或内联覆盖.
    std::string camera_file;
    if(const JsonValue *cf = root.find("camera_file"))
    {
        camera_file = json_read_string(cf, "camera_file", "");
    }
    else if(const JsonValue *cobj = root.find("camera"))
    {
        if(const JsonValue *inner_f = cobj->find("file"))
        {
            camera_file = json_read_string(inner_f, "camera.file", "");
        }
    }

    int camera_id = 0;
    if(const JsonValue *cid = root.find("camera_id"))
    {
        if(cid->type == JsonValue::kNumber) camera_id = static_cast<int>(cid->num_val);
    }

    const JsonValue *cam_obj = root.find("camera");
    bool auto_cam            = false;
    bool has_explicit_pose   = !camera_file.empty();
    if(cam_obj && cam_obj->type == JsonValue::kObject)
    {
        if(const JsonValue *cid = cam_obj->find("id"))
        {
            if(cid->type == JsonValue::kNumber) camera_id = static_cast<int>(cid->num_val);
        }
        if(const JsonValue *av = cam_obj->find("auto"))
        {
            if(av->type == JsonValue::kBool) auto_cam = av->bool_val;
        }
        if(cam_obj->find("viewmat") || cam_obj->find("position") || cam_obj->find("rotation"))
        {
            has_explicit_pose = true;
        }
    }
    if(!has_explicit_pose && cfg.gaussians.size() > 1)
    {
        auto_cam = true;
    }

    bool has_cx = false;
    bool has_cy = false;
    if(!camera_file.empty())
    {
        load_camera_from_file(resolve_relative_to_config(json_path, camera_file),
                              cfg.camera, has_cx, has_cy, cfg.orbit_target, cfg.has_orbit_target, camera_id);
    }
    else if(auto_cam)
    {
        uint32_t w = 640, h = 427;
        Vec3 bg = has_file_bg ? file_bg : Vec3(0.04f, 0.05f, 0.07f);
        if(cam_obj && cam_obj->type == JsonValue::kObject)
        {
            if(const JsonValue *v = cam_obj->find("width"))  w = json_read_u32(v, "camera.width", w);
            if(const JsonValue *v = cam_obj->find("height")) h = json_read_u32(v, "camera.height", h);
        }
        cfg.camera = make_auto_camera(cfg.gaussians, bg, w, h);
        has_cx = has_cy = true;
    }
    else if(has_file_bg)
    {
        cfg.camera.background = file_bg;
    }

    if(cam_obj)
    {
        apply_camera_json(root, cfg.camera, has_cx, has_cy, cfg.orbit_target, cfg.has_orbit_target, camera_id);
    }

    if(!has_cx) cfg.camera.cx = 0.5f * static_cast<float>(cfg.camera.width);
    if(!has_cy) cfg.camera.cy = 0.5f * static_cast<float>(cfg.camera.height);
    if(!cfg.has_orbit_target)
    {
        compute_bbox_center(cfg.gaussians, cfg.orbit_target);
    }
    return cfg;
}
