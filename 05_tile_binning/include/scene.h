#pragma once

#include "json_reader.h"
#include "simple_types.h"

#include <cstdint>
#include <string>
#include <vector>

bool is_binary_magic_file(const std::string &path, uint32_t expected_magic);

bool load_scene_bin(const std::string &path, std::vector<Gaussian> &gaussians, Vec3 &background);
bool load_splat_file(const std::string &path, std::vector<Gaussian> &gaussians);
bool load_camera_bin(const std::string &path, Camera &camera);

Camera make_auto_camera(const std::vector<Gaussian> &gaussians, const Vec3 &background, uint32_t width = 640, uint32_t height = 427);

void apply_gaussians_json(const JsonValue &root, std::vector<Gaussian> &gaussians);
void apply_camera_json(
    const JsonValue &root, Camera &camera, bool &has_cx, bool &has_cy, float orbit_target[3], bool &has_target, int camera_id = 0);

void load_gaussians_from_file(const std::string &path, std::vector<Gaussian> &gaussians, Vec3 *out_bg = nullptr, bool *out_has_bg = nullptr);
void load_camera_from_file(
    const std::string &path, Camera &camera, bool &has_cx, bool &has_cy, float orbit_target[3], bool &has_target, int camera_id = 0);
