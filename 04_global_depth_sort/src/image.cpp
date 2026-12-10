#include "image.h"

#include <algorithm>
#include <fstream>

bool write_ppm(const std::string &path, const std::vector<Vec3> &image, uint32_t width, uint32_t height)
{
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
