#include "image.h"

#include <algorithm>
#include <fstream>
#include <limits>

bool write_ppm(const std::string &path, const std::vector<Vec3> &image, uint32_t width, uint32_t height)
{
    const uint64_t pixel_count = static_cast<uint64_t>(width) * height;
    if(width == 0 || height == 0 ||
       pixel_count > std::numeric_limits<std::size_t>::max() ||
       image.size() != static_cast<std::size_t>(pixel_count))
    {
        return false;
    }

    std::ofstream out(path.c_str(), std::ios::binary);
    if(!out) return false;
    out << "P6\n" << width << " " << height << "\n255\n";
    for(std::size_t i = 0; i < image.size(); ++i)
    {
        const Vec3 &p   = image[i];
        const auto u8   = [](float v) { return static_cast<char>((std::min)(1.0f, (std::max)(0.0f, v)) * 255.0f + 0.5f); };
        out.put(u8(p.x));
        out.put(u8(p.y));
        out.put(u8(p.z));
    }
    return static_cast<bool>(out);
}
