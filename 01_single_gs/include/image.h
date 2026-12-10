#pragma once

#include "simple_types.h"

#include <cstdint>
#include <string>
#include <vector>

bool write_ppm(const std::string &path, const std::vector<Vec3> &image, uint32_t width, uint32_t height);
