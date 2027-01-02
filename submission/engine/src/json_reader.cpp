#include "json_reader.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

const JsonValue *JsonValue::find(const std::string &key) const
{
    if(type != kObject) return nullptr;
    std::map<std::string, JsonValue>::const_iterator it = obj_val.find(key);
    return (it == obj_val.end()) ? nullptr : &it->second;
}

namespace
{
class JsonParser
{
public:
    explicit JsonParser(const std::string &src) : src_(src), pos_(0) {}

    JsonValue parse_root()
    {
        skip_ws();
        JsonValue v = parse_value();
        skip_ws();
        if(pos_ != src_.size())
        {
            throw std::runtime_error("JSON syntax error: unexpected trailing characters");
        }
        return v;
    }

private:
    void skip_ws()
    {
        while(pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    }

    char peek() const
    {
        if(pos_ >= src_.size()) throw std::runtime_error("JSON syntax error: unexpected end of file");
        return src_[pos_];
    }

    char get()
    {
        char c = peek();
        ++pos_;
        return c;
    }

    void expect(char expected)
    {
        skip_ws();
        char c = get();
        if(c != expected)
        {
            throw std::runtime_error(std::string("JSON syntax error: expected '") + expected + "'");
        }
    }

    uint32_t parse_hex4()
    {
        uint32_t value = 0;
        for(int i = 0; i < 4; ++i)
        {
            const char c = get();
            int digit = -1;
            if(c >= '0' && c <= '9') digit = c - '0';
            else if(c >= 'a' && c <= 'f') digit = c - 'a' + 10;
            else if(c >= 'A' && c <= 'F') digit = c - 'A' + 10;
            if(digit < 0) throw std::runtime_error("JSON syntax error: invalid Unicode escape");
            value = (value << 4) | static_cast<uint32_t>(digit);
        }
        return value;
    }

    static void append_utf8(std::string &out, uint32_t codepoint)
    {
        if(codepoint <= 0x7f)
        {
            out.push_back(static_cast<char>(codepoint));
        }
        else if(codepoint <= 0x7ff)
        {
            out.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
            out.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
        }
        else if(codepoint <= 0xffff)
        {
            out.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
            out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
        }
        else
        {
            out.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
            out.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
        }
    }

    JsonValue parse_value()
    {
        skip_ws();
        char c = peek();
        if(c == '{') return parse_object();
        if(c == '[') return parse_array();
        if(c == '"')
        {
            JsonValue v;
            v.type    = JsonValue::kString;
            v.str_val = parse_string();
            return v;
        }
        if(c == 't' && src_.compare(pos_, 4, "true") == 0)
        {
            pos_ += 4;
            JsonValue v;
            v.type     = JsonValue::kBool;
            v.bool_val = true;
            return v;
        }
        if(c == 'f' && src_.compare(pos_, 5, "false") == 0)
        {
            pos_ += 5;
            JsonValue v;
            v.type     = JsonValue::kBool;
            v.bool_val = false;
            return v;
        }
        if(c == 'n' && src_.compare(pos_, 4, "null") == 0)
        {
            pos_ += 4;
            return JsonValue{};
        }
        if(c == '-' || std::isdigit(static_cast<unsigned char>(c)))
        {
            return parse_number();
        }
        throw std::runtime_error(std::string("JSON syntax error: unexpected character '") + c + "'");
    }

    std::string parse_string()
    {
        expect('"');
        std::string out;
        while(pos_ < src_.size())
        {
            char c = get();
            if(c == '"') return out;
            if(c == '\\')
            {
                char esc = get();
                switch(esc)
                {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                {
                    uint32_t codepoint = parse_hex4();
                    if(codepoint >= 0xd800 && codepoint <= 0xdbff)
                    {
                        if(get() != '\\' || get() != 'u')
                            throw std::runtime_error("JSON syntax error: missing low surrogate");
                        const uint32_t low = parse_hex4();
                        if(low < 0xdc00 || low > 0xdfff)
                            throw std::runtime_error("JSON syntax error: invalid low surrogate");
                        codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
                    }
                    else if(codepoint >= 0xdc00 && codepoint <= 0xdfff)
                    {
                        throw std::runtime_error("JSON syntax error: unexpected low surrogate");
                    }
                    append_utf8(out, codepoint);
                    break;
                }
                default: throw std::runtime_error("JSON syntax error: invalid string escape");
                }
            }
            else
            {
                if(static_cast<unsigned char>(c) < 0x20)
                    throw std::runtime_error("JSON syntax error: unescaped control character in string");
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON syntax error: unterminated string");
    }

    JsonValue parse_number()
    {
        const char *start = src_.c_str() + pos_;
        char *end         = nullptr;
        double val        = std::strtod(start, &end);
        if(end == start) throw std::runtime_error("JSON syntax error: invalid number");
        pos_ = static_cast<std::size_t>(end - src_.c_str());
        JsonValue v;
        v.type    = JsonValue::kNumber;
        v.num_val = val;
        return v;
    }

    JsonValue parse_array()
    {
        expect('[');
        JsonValue arr;
        arr.type = JsonValue::kArray;
        skip_ws();
        if(peek() == ']')
        {
            get();
            return arr;
        }
        while(true)
        {
            arr.arr_val.push_back(parse_value());
            skip_ws();
            char c = get();
            if(c == ']') break;
            if(c != ',') throw std::runtime_error("JSON syntax error: expected ',' or ']' in array");
        }
        return arr;
    }

    JsonValue parse_object()
    {
        expect('{');
        JsonValue obj;
        obj.type = JsonValue::kObject;
        skip_ws();
        if(peek() == '}')
        {
            get();
            return obj;
        }
        while(true)
        {
            skip_ws();
            std::string key = parse_string();
            expect(':');
            obj.obj_val[key] = parse_value();
            skip_ws();
            char c = get();
            if(c == '}') break;
            if(c != ',') throw std::runtime_error("JSON syntax error: expected ',' or '}' in object");
        }
        return obj;
    }

    const std::string &src_;
    std::size_t pos_;
};
} // namespace

JsonValue parse_json_string(const std::string &src)
{
    std::string content = src;
    if(content.size() >= 3 &&
       static_cast<unsigned char>(content[0]) == 0xEF &&
       static_cast<unsigned char>(content[1]) == 0xBB &&
       static_cast<unsigned char>(content[2]) == 0xBF)
    {
        content.erase(0, 3);
    }
    JsonParser parser(content);
    return parser.parse_root();
}

JsonValue parse_json_file(const std::string &path)
{
    std::ifstream in(path.c_str(), std::ios::binary);
    if(!in)
    {
        throw std::runtime_error("Failed to open JSON file: " + path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return parse_json_string(ss.str());
}

void json_read_float_array(const JsonValue *val, const char *name, float *dst, std::size_t n)
{
    if(!val) return;
    if(val->type != JsonValue::kArray || val->arr_val.size() != n)
    {
        throw std::runtime_error(std::string("JSON config error: '") + name + "' must be an array of " +
                                 std::to_string(n) + " numbers");
    }
    for(std::size_t i = 0; i < n; ++i)
    {
        if(val->arr_val[i].type != JsonValue::kNumber)
        {
            throw std::runtime_error(std::string("JSON config error: '") + name + "' elements must be numbers");
        }
        if(!std::isfinite(val->arr_val[i].num_val) ||
           val->arr_val[i].num_val < -std::numeric_limits<float>::max() ||
           val->arr_val[i].num_val > std::numeric_limits<float>::max())
        {
            throw std::runtime_error(std::string("JSON config error: '") + name + "' elements must be finite floats");
        }
        dst[i] = static_cast<float>(val->arr_val[i].num_val);
    }
}

float json_read_float(const JsonValue *val, const char *name, float fallback)
{
    if(!val) return fallback;
    if(val->type != JsonValue::kNumber)
    {
        throw std::runtime_error(std::string("JSON config error: '") + name + "' must be a number");
    }
    if(!std::isfinite(val->num_val) ||
       val->num_val < -std::numeric_limits<float>::max() ||
       val->num_val > std::numeric_limits<float>::max())
    {
        throw std::runtime_error(std::string("JSON config error: '") + name + "' must be a finite float");
    }
    return static_cast<float>(val->num_val);
}

uint32_t json_read_u32(const JsonValue *val, const char *name, uint32_t fallback)
{
    if(!val) return fallback;
    if(val->type != JsonValue::kNumber || !std::isfinite(val->num_val) ||
       val->num_val <= 0.0 || std::floor(val->num_val) != val->num_val ||
       val->num_val > std::numeric_limits<uint32_t>::max())
    {
        throw std::runtime_error(std::string("JSON config error: '") + name + "' must be a positive integer");
    }
    return static_cast<uint32_t>(val->num_val);
}

std::string json_read_string(const JsonValue *val, const char *name, const std::string &fallback)
{
    if(!val) return fallback;
    if(val->type != JsonValue::kString)
    {
        throw std::runtime_error(std::string("JSON config error: '") + name + "' must be a string");
    }
    return val->str_val;
}
