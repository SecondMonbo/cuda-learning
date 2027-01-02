#include "scene.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace
{
constexpr uint32_t kSceneMagic  = 0x43535253u; // "SRSC"
constexpr uint32_t kCameraMagic = 0x53435243u; // "CRCS"
constexpr uint32_t kVersion     = 1u;
constexpr float kSH_C0          = 0.28209479177387814f;
constexpr std::size_t kSplatStride = 32u;

template<typename T>
bool read_pod(std::ifstream &in, T &value)
{
    return static_cast<bool>(in.read(reinterpret_cast<char *>(&value), sizeof(T)));
}

bool ends_with_ci(const std::string &str, const std::string &suffix)
{
    if(str.size() < suffix.size()) return false;
    const std::size_t off = str.size() - suffix.size();
    for(std::size_t i = 0; i < suffix.size(); ++i)
    {
        if(std::tolower(static_cast<unsigned char>(str[off + i])) !=
           std::tolower(static_cast<unsigned char>(suffix[i])))
        {
            return false;
        }
    }
    return true;
}

void build_lookat_viewmat(const float eye[3], const float target[3], const float up[3], float viewmat[16])
{
    float fx = target[0] - eye[0];
    float fy = target[1] - eye[1];
    float fz = target[2] - eye[2];
    const float flen = std::sqrt(fx * fx + fy * fy + fz * fz);
    if(flen > 1e-8f) { fx /= flen; fy /= flen; fz /= flen; }
    else { fx = 0.0f; fy = 0.0f; fz = 1.0f; }

    float rx = fy * up[2] - fz * up[1];
    float ry = fz * up[0] - fx * up[2];
    float rz = fx * up[1] - fy * up[0];
    const float rlen = std::sqrt(rx * rx + ry * ry + rz * rz);
    if(rlen > 1e-8f) { rx /= rlen; ry /= rlen; rz /= rlen; }
    else { rx = 1.0f; ry = 0.0f; rz = 0.0f; }

    const float dx = fy * rz - fz * ry;
    const float dy = fz * rx - fx * rz;
    const float dz = fx * ry - fy * rx;

    viewmat[0]  = rx; viewmat[1]  = ry; viewmat[2]  = rz; viewmat[3]  = -(rx * eye[0] + ry * eye[1] + rz * eye[2]);
    viewmat[4]  = dx; viewmat[5]  = dy; viewmat[6]  = dz; viewmat[7]  = -(dx * eye[0] + dy * eye[1] + dz * eye[2]);
    viewmat[8]  = fx; viewmat[9]  = fy; viewmat[10] = fz; viewmat[11] = -(fx * eye[0] + fy * eye[1] + fz * eye[2]);
    viewmat[12] = 0.0f; viewmat[13] = 0.0f; viewmat[14] = 0.0f; viewmat[15] = 1.0f;
}

Vec3 dc_to_rgb(float r, float g, float b, bool preserve_range = false)
{
    const auto channel = [preserve_range](float dc) {
        const float rgb = 0.5f + kSH_C0 * dc;
        return preserve_range ? rgb : std::fmin(1.0f, std::fmax(0.0f, rgb));
    };
    return Vec3(channel(r), channel(g), channel(b));
}

void parse_single_gaussian_obj(const JsonValue *obj, Gaussian &gaussian)
{
    if(!obj || obj->type != JsonValue::kObject)
    {
        throw std::runtime_error("JSON error: gaussian entry must be an object");
    }

    float tmp3[3] = {0.0f, 0.0f, 0.0f};
    if(const JsonValue *v = obj->find("position"))
    {
        json_read_float_array(v, "gaussian.position", tmp3, 3);
        gaussian.position = Vec3(tmp3[0], tmp3[1], tmp3[2]);
    }
    if(const JsonValue *v = obj->find("scale"))
    {
        json_read_float_array(v, "gaussian.scale", tmp3, 3);
        gaussian.scale = Vec3(tmp3[0], tmp3[1], tmp3[2]);
    }
    if(const JsonValue *v = obj->find("quat"))
    {
        float tmp4[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        json_read_float_array(v, "gaussian.quat", tmp4, 4);
        gaussian.quat = Vec4(tmp4[0], tmp4[1], tmp4[2], tmp4[3]);
    }
    if(const JsonValue *v = obj->find("opacity"))
    {
        gaussian.opacity = json_read_float(v, "gaussian.opacity", gaussian.opacity);
    }
    if(const JsonValue *rest = obj->find("sh_rest"))
    {
        if(rest->type != JsonValue::kArray || rest->arr_val.size() != kSHRestCount)
            throw std::runtime_error("JSON error: 'gaussian.sh_rest' must contain 15 RGB triples");
        for(int i = 0; i < kSHRestCount; ++i)
        {
            json_read_float_array(&rest->arr_val[i], "gaussian.sh_rest coefficient", tmp3, 3);
            gaussian.sh_rest[i] = Vec3(tmp3[0], tmp3[1], tmp3[2]);
        }
        gaussian.has_sh_rest = true;
    }
    if(const JsonValue *v = obj->find("sh_dc"))
    {
        json_read_float_array(v, "gaussian.sh_dc", tmp3, 3);
        gaussian.color = dc_to_rgb(tmp3[0], tmp3[1], tmp3[2], gaussian.has_sh_rest);
    }
    else if(const JsonValue *c = obj->find("color"))
    {
        json_read_float_array(c, "gaussian.color", tmp3, 3);
        const auto channel = [](float value) { return std::fmin(1.0f, std::fmax(0.0f, value)); };
        gaussian.color = Vec3(channel(tmp3[0]), channel(tmp3[1]), channel(tmp3[2]));
    }
}
} // namespace

bool is_binary_magic_file(const std::string &path, uint32_t expected_magic)
{
    std::ifstream in(path.c_str(), std::ios::binary);
    if(!in) return false;
    uint32_t magic = 0;
    return read_pod(in, magic) && magic == expected_magic;
}

bool load_scene_bin(const std::string &path, std::vector<Gaussian> &gaussians, Vec3 &background)
{
    std::ifstream in(path.c_str(), std::ios::binary);
    if(!in) return false;

    uint32_t magic = 0, version = 0, count = 0;
    if(!read_pod(in, magic) || !read_pod(in, version) || !read_pod(in, count)) return false;
    if(magic != kSceneMagic || version != kVersion) return false;

    float bg[3] = {0.0f, 0.0f, 0.0f};
    for(int i = 0; i < 3; ++i)
    {
        if(!read_pod(in, bg[i])) return false;
    }
    background = Vec3(bg[0], bg[1], bg[2]);
    gaussians.resize(count);

    for(std::size_t idx = 0; idx < gaussians.size(); ++idx)
    {
        float values[14];
        for(int j = 0; j < 14; ++j)
        {
            if(!read_pod(in, values[j])) return false;
        }
        Gaussian &g = gaussians[idx];
        g.position  = Vec3(values[0], values[1], values[2]);
        g.scale     = Vec3(values[3], values[4], values[5]);
        g.quat      = Vec4(values[6], values[7], values[8], values[9]);
        g.opacity   = values[10];
        g.color     = dc_to_rgb(values[11], values[12], values[13]);
    }
    return true;
}

bool load_splat_file(const std::string &path, std::vector<Gaussian> &gaussians)
{
    std::ifstream in(path.c_str(), std::ios::binary | std::ios::ate);
    if(!in) return false;

    const std::streamoff raw_size = in.tellg();
    if(raw_size <= 0 || static_cast<std::size_t>(raw_size) % kSplatStride != 0)
    {
        return false;
    }
    in.seekg(0, std::ios::beg);

    const std::size_t byte_size = static_cast<std::size_t>(raw_size);
    const std::size_t count     = byte_size / kSplatStride;
    std::vector<uint8_t> buf(byte_size);
    if(!in.read(reinterpret_cast<char *>(buf.data()), raw_size))
    {
        return false;
    }

    gaussians.resize(count);
    for(std::size_t i = 0; i < count; ++i)
    {
        const uint8_t *rec = buf.data() + i * kSplatStride;
        float values[6];
        std::memcpy(values, rec, sizeof(values));

        Gaussian &g = gaussians[i];
        g.position  = Vec3(values[0], values[1], values[2]);
        g.scale     = Vec3(values[3], values[4], values[5]);

        const float r = static_cast<float>(rec[24]) / 255.0f;
        const float gr = static_cast<float>(rec[25]) / 255.0f;
        const float b = static_cast<float>(rec[26]) / 255.0f;
        g.opacity     = static_cast<float>(rec[27]) / 255.0f;

        float q0 = static_cast<float>(rec[28]) / 128.0f - 1.0f;
        float q1 = static_cast<float>(rec[29]) / 128.0f - 1.0f;
        float q2 = static_cast<float>(rec[30]) / 128.0f - 1.0f;
        float q3 = static_cast<float>(rec[31]) / 128.0f - 1.0f;
        const float qn = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        if(qn < 1e-8f)
        {
            g.quat = Vec4(1.0f, 0.0f, 0.0f, 0.0f);
        }
        else
        {
            const float inv = 1.0f / qn;
            g.quat          = Vec4(q0 * inv, q1 * inv, q2 * inv, q3 * inv);
        }

        g.color = Vec3(r, gr, b);
    }
    return true;
}

bool load_camera_bin(const std::string &path, Camera &camera)
{
    std::ifstream in(path.c_str(), std::ios::binary);
    if(!in) return false;

    uint32_t magic = 0, version = 0;
    if(!read_pod(in, magic) || !read_pod(in, version)) return false;
    if(magic != kCameraMagic || version != kVersion) return false;

    if(!read_pod(in, camera.width) || !read_pod(in, camera.height)) return false;
    if(!read_pod(in, camera.fx) || !read_pod(in, camera.fy) ||
       !read_pod(in, camera.cx) || !read_pod(in, camera.cy)) return false;

    for(int i = 0; i < 16; ++i)
    {
        if(!read_pod(in, camera.viewmat[i])) return false;
    }
    float bg[3] = {0.0f, 0.0f, 0.0f};
    for(int i = 0; i < 3; ++i)
    {
        if(!read_pod(in, bg[i])) return false;
    }
    camera.background = Vec3(bg[0], bg[1], bg[2]);
    return true;
}

Camera make_auto_camera(const std::vector<Gaussian> &gaussians, const Vec3 &background, uint32_t width, uint32_t height)
{
    Camera camera;
    camera.width  = (width != 0) ? width : 640;
    camera.height = (height != 0) ? height : 427;
    camera.cx     = 0.5f * static_cast<float>(camera.width);
    camera.cy     = 0.5f * static_cast<float>(camera.height);

    const float kFovDeg  = 50.0f;
    const float half_fov = 0.5f * kFovDeg * 3.14159265358979323846f / 180.0f;
    camera.fx = camera.fy = 0.5f * static_cast<float>(camera.width) / std::tan(half_fov);

    camera.viewmat[0] = camera.viewmat[5] = camera.viewmat[10] = camera.viewmat[15] = 1.0f;
    if(!gaussians.empty())
    {
        const Vec3 &first = gaussians.front().position;
        float lo_x = first.x, lo_y = first.y, lo_z = first.z;
        float hi_x = first.x, hi_y = first.y, hi_z = first.z;
        for(std::size_t i = 0; i < gaussians.size(); ++i)
        {
            const Vec3 &p = gaussians[i].position;
            const Vec3 &scale = gaussians[i].scale;
            const float extent = 3.5f * (std::max)((std::max)(std::fabs(scale.x), std::fabs(scale.y)),
                                                   std::fabs(scale.z));
            if(!std::isfinite(extent))
                throw std::runtime_error("Cannot frame a scene with non-finite Gaussian scale.");
            lo_x = (std::min)(lo_x, p.x - extent); lo_y = (std::min)(lo_y, p.y - extent); lo_z = (std::min)(lo_z, p.z - extent);
            hi_x = (std::max)(hi_x, p.x + extent); hi_y = (std::max)(hi_y, p.y + extent); hi_z = (std::max)(hi_z, p.z + extent);
        }
        const Vec3 center((lo_x + hi_x) * 0.5f, (lo_y + hi_y) * 0.5f, (lo_z + hi_z) * 0.5f);
        const float half_x   = (hi_x - lo_x) * 0.5f;
        const float half_y   = (hi_y - lo_y) * 0.5f;
        const float half_z   = (hi_z - lo_z) * 0.5f;
        const float tan_h    = 0.5f * static_cast<float>(camera.width) / camera.fx;
        const float tan_v    = 0.5f * static_cast<float>(camera.height) / camera.fy;
        const float distance = (std::max)(0.5f,
            (std::max)(half_z + half_x / tan_h, half_z + half_y / tan_v)) * 1.05f;

        const Vec3 position(center.x, center.y, center.z + distance);
        camera.viewmat[0]  = -1.0f; camera.viewmat[1]  = 0.0f; camera.viewmat[2]  =  0.0f; camera.viewmat[3]  =  position.x;
        camera.viewmat[4]  =  0.0f; camera.viewmat[5]  = 1.0f; camera.viewmat[6]  =  0.0f; camera.viewmat[7]  = -position.y;
        camera.viewmat[8]  =  0.0f; camera.viewmat[9]  = 0.0f; camera.viewmat[10] = -1.0f; camera.viewmat[11] =  position.z;
        camera.viewmat[12] =  0.0f; camera.viewmat[13] = 0.0f; camera.viewmat[14] =  0.0f; camera.viewmat[15] =  1.0f;
    }

    camera.background = background;
    return camera;
}

void apply_gaussians_json(const JsonValue &root, std::vector<Gaussian> &gaussians)
{
    if(const JsonValue *arr = root.find("gaussians"))
    {
        if(arr->type != JsonValue::kArray || arr->arr_val.empty())
        {
            throw std::runtime_error("JSON error: 'gaussians' must be a non-empty array");
        }
        gaussians.resize(arr->arr_val.size());
        for(std::size_t i = 0; i < arr->arr_val.size(); ++i)
        {
            parse_single_gaussian_obj(&arr->arr_val[i], gaussians[i]);
        }
        return;
    }

    const JsonValue *obj = root.find("gaussian");
    if(!obj) obj = &root;
    if(gaussians.empty()) gaussians.resize(1);
    parse_single_gaussian_obj(obj, gaussians[0]);
}

void apply_camera_json(
    const JsonValue &root, Camera &camera, bool &has_cx, bool &has_cy, float orbit_target[3], bool &has_target, int camera_id)
{
    const JsonValue *obj = nullptr;
    if(root.type == JsonValue::kArray)
    {
        if(root.arr_val.empty()) throw std::runtime_error("JSON error: cameras array is empty");
        for(std::size_t i = 0; i < root.arr_val.size(); ++i)
        {
            const JsonValue *id_v = root.arr_val[i].find("id");
            if(id_v && id_v->type == JsonValue::kNumber && static_cast<int>(id_v->num_val) == camera_id)
            {
                obj = &root.arr_val[i];
                break;
            }
        }
        if(!obj)
        {
            const std::size_t idx = (camera_id >= 0 && static_cast<std::size_t>(camera_id) < root.arr_val.size())
                                        ? static_cast<std::size_t>(camera_id)
                                        : 0;
            obj = &root.arr_val[idx];
        }
    }
    else
    {
        obj = root.find("camera");
        if(!obj) obj = &root;
    }

    if(!obj || obj->type != JsonValue::kObject)
    {
        throw std::runtime_error("JSON error: camera entry must be an object");
    }

    const uint32_t old_w = camera.width;
    const uint32_t old_h = camera.height;
    const bool has_new_w = (obj->find("width") != nullptr);
    const bool has_new_h = (obj->find("height") != nullptr);

    if(const JsonValue *v = obj->find("width"))  camera.width  = json_read_u32(v, "camera.width", camera.width);
    if(const JsonValue *v = obj->find("height")) camera.height = json_read_u32(v, "camera.height", camera.height);

    // 若外部 cameras.json 自带高分辨率内参，而主配置覆盖了宽高但未重写 fx/fy，则按比例缩放内参.
    if(has_new_w && obj->find("fx") == nullptr && old_w > 0 && camera.fx > 0.0f)
    {
        camera.fx *= static_cast<float>(camera.width) / static_cast<float>(old_w);
    }
    if(has_new_h && obj->find("fy") == nullptr && old_h > 0 && camera.fy > 0.0f)
    {
        camera.fy *= static_cast<float>(camera.height) / static_cast<float>(old_h);
    }

    if(const JsonValue *v = obj->find("fx"))     camera.fx     = json_read_float(v, "camera.fx", camera.fx);
    if(const JsonValue *v = obj->find("fy"))     camera.fy     = json_read_float(v, "camera.fy", camera.fy);
    if(const JsonValue *v = obj->find("cx"))     { camera.cx   = json_read_float(v, "camera.cx", camera.cx); has_cx = true; }
    if(const JsonValue *v = obj->find("cy"))     { camera.cy   = json_read_float(v, "camera.cy", camera.cy); has_cy = true; }

    if(const JsonValue *v = obj->find("viewmat"))
    {
        json_read_float_array(v, "camera.viewmat", camera.viewmat, 16);
    }
    else if(const JsonValue *rot_v = obj->find("rotation"))
    {
        // 支持 c2w 格式的 cameras.json（含 3x3 rotation 与 position）.
        if(rot_v->type != JsonValue::kArray || rot_v->arr_val.size() != 3)
        {
            throw std::runtime_error("JSON error: camera.rotation must be a 3x3 array");
        }
        float R_c2w[3][3] = {{0.0f}};
        for(int r = 0; r < 3; ++r)
        {
            json_read_float_array(&rot_v->arr_val[r], "camera.rotation row", R_c2w[r], 3);
        }
        float pos[3] = {0.0f, 0.0f, 0.0f};
        json_read_float_array(obj->find("position"), "camera.position", pos, 3);

        for(int r = 0; r < 3; ++r)
        {
            for(int c = 0; c < 3; ++c)
            {
                camera.viewmat[r * 4 + c] = R_c2w[c][r];
            }
            camera.viewmat[r * 4 + 3] = -(R_c2w[0][r] * pos[0] + R_c2w[1][r] * pos[1] + R_c2w[2][r] * pos[2]);
        }
        camera.viewmat[12] = camera.viewmat[13] = camera.viewmat[14] = 0.0f;
        camera.viewmat[15] = 1.0f;
    }
    else if(const JsonValue *eye_v = obj->find("position"))
    {
        float eye[3]    = {0.0f, 0.0f, -1.0f};
        float target[3] = {orbit_target[0], orbit_target[1], orbit_target[2]};
        float up[3]     = {0.0f, -1.0f, 0.0f};
        json_read_float_array(eye_v, "camera.position", eye, 3);
        if(const JsonValue *t = obj->find("target"))
        {
            json_read_float_array(t, "camera.target", target, 3);
            for(int i = 0; i < 3; ++i) orbit_target[i] = target[i];
            has_target = true;
        }
        if(const JsonValue *u = obj->find("up"))
        {
            json_read_float_array(u, "camera.up", up, 3);
        }
        build_lookat_viewmat(eye, target, up, camera.viewmat);
    }

    if(const JsonValue *t = obj->find("target"))
    {
        json_read_float_array(t, "camera.target", orbit_target, 3);
        has_target = true;
    }
    if(const JsonValue *v = obj->find("background"))
    {
        float bg[3] = {0.0f, 0.0f, 0.0f};
        json_read_float_array(v, "camera.background", bg, 3);
        camera.background = Vec3(bg[0], bg[1], bg[2]);
    }
}

void load_gaussians_from_file(const std::string &path, std::vector<Gaussian> &gaussians, Vec3 *out_bg, bool *out_has_bg)
{
    if(is_binary_magic_file(path, kSceneMagic))
    {
        Vec3 bg;
        if(!load_scene_bin(path, gaussians, bg) || gaussians.empty())
        {
            throw std::runtime_error("Failed to load binary scene file or empty scene: " + path);
        }
        if(out_bg)     *out_bg     = bg;
        if(out_has_bg) *out_has_bg = true;
        return;
    }

    if(ends_with_ci(path, ".splat"))
    {
        if(!load_splat_file(path, gaussians) || gaussians.empty())
        {
            throw std::runtime_error("Failed to load .splat file: " + path);
        }
        return;
    }

    const JsonValue root = parse_json_file(path);
    gaussians.clear();
    apply_gaussians_json(root, gaussians);
    if(out_bg && out_has_bg)
    {
        if(const JsonValue *bgv = root.find("background"))
        {
            float bg[3] = {0.0f, 0.0f, 0.0f};
            json_read_float_array(bgv, "background", bg, 3);
            *out_bg     = Vec3(bg[0], bg[1], bg[2]);
            *out_has_bg = true;
        }
    }
}

void load_camera_from_file(
    const std::string &path, Camera &camera, bool &has_cx, bool &has_cy, float orbit_target[3], bool &has_target, int camera_id)
{
    if(is_binary_magic_file(path, kCameraMagic))
    {
        if(!load_camera_bin(path, camera))
        {
            throw std::runtime_error("Failed to load binary camera file: " + path);
        }
        has_cx = true;
        has_cy = true;
        return;
    }

    const JsonValue root = parse_json_file(path);
    apply_camera_json(root, camera, has_cx, has_cy, orbit_target, has_target, camera_id);
}
