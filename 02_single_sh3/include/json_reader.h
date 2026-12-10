#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct JsonValue
{
    enum Type { kNull, kBool, kNumber, kString, kArray, kObject };

    Type type      = kNull;
    bool bool_val  = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    const JsonValue *find(const std::string &key) const;
};

JsonValue parse_json_string(const std::string &src);
JsonValue parse_json_file(const std::string &path);

void json_read_float_array(const JsonValue *val, const char *name, float *dst, std::size_t n);
float json_read_float(const JsonValue *val, const char *name, float fallback);
uint32_t json_read_u32(const JsonValue *val, const char *name, uint32_t fallback);
std::string json_read_string(const JsonValue *val, const char *name, const std::string &fallback);
