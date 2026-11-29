#include "targets/deepseek_v4_1_flash/impl/frontend/python_json.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <stdexcept>
#include <system_error>

namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {

PythonJson PythonJson::string(std::string value) {
    PythonJson result;
    result.kind_ = Kind::String;
    result.text_ = std::move(value);
    return result;
}

PythonJson PythonJson::object() {
    PythonJson result;
    result.kind_ = Kind::Object;
    return result;
}

const PythonJson* PythonJson::find(std::string_view key) const noexcept {
    const auto found = std::find_if(members_.begin(), members_.end(),
                                    [&](const auto& member) { return member.first == key; });
    return found == members_.end() ? nullptr : &found->second;
}

void PythonJson::set(const std::string& key, PythonJson value) {
    const auto found = std::find_if(members_.begin(), members_.end(),
                                    [&](const auto& member) { return member.first == key; });
    if (found != members_.end()) {
        found->second = std::move(value);
    } else {
        members_.emplace_back(key, std::move(value));
    }
}

PythonJson PythonJson::erase(std::string_view key) {
    const auto found = std::find_if(members_.begin(), members_.end(),
                                    [&](const auto& member) { return member.first == key; });
    if (found == members_.end()) { return {}; }
    PythonJson value = std::move(found->second);
    members_.erase(found);
    return value;
}

// nlohmann SAX consumer that builds the Python value tree. Integer literals beyond 64 bits arrive
// as floats with their source text and stay exact integers, as Python's int does.
class PythonJsonBuilder {
public:
    using Json = nlohmann::json;

    bool null() { return place(PythonJson{}); }

    bool boolean(bool value) {
        PythonJson result;
        result.kind_    = PythonJson::Kind::Boolean;
        result.boolean_ = value;
        return place(std::move(result));
    }

    bool number_integer(Json::number_integer_t value) { return integer(std::to_string(value)); }

    bool number_unsigned(Json::number_unsigned_t value) { return integer(std::to_string(value)); }

    bool number_float(Json::number_float_t value, const Json::string_t& literal) {
        if (literal.find_first_of(".eE") == std::string::npos) { return integer(literal); }
        PythonJson result;
        result.kind_  = PythonJson::Kind::Float;
        result.float_ = value;
        return place(std::move(result));
    }

    bool string(Json::string_t& value) { return place(PythonJson::string(std::move(value))); }

    bool binary(Json::binary_t& /*value*/) {
        throw std::invalid_argument("binary values are not JSON");
    }

    bool start_object(std::size_t /*elements*/) {
        stack_.push_back({PythonJson::object(), {}});
        return true;
    }

    bool key(Json::string_t& value) {
        stack_.back().key = std::move(value);
        return true;
    }

    bool end_object() { return close(); }

    bool start_array(std::size_t /*elements*/) {
        PythonJson array;
        array.kind_ = PythonJson::Kind::Array;
        stack_.push_back({std::move(array), {}});
        return true;
    }

    bool end_array() { return close(); }

    bool parse_error(std::size_t /*position*/, const std::string& /*token*/,
                     const nlohmann::detail::exception& error) {
        throw std::invalid_argument(std::string("malformed JSON: ") + error.what());
    }

    [[nodiscard]] PythonJson take() { return std::move(root_); }

private:
    struct Frame {
        PythonJson value;
        std::string key;
    };

    bool integer(const std::string& digits) {
        PythonJson result;
        result.kind_ = PythonJson::Kind::Integer;
        result.text_ = digits;
        return place(std::move(result));
    }

    bool place(PythonJson value) {
        if (stack_.empty()) {
            root_ = std::move(value);
        } else if (stack_.back().value.kind_ == PythonJson::Kind::Array) {
            stack_.back().value.items_.push_back(std::move(value));
        } else {
            stack_.back().value.set(stack_.back().key, std::move(value));
        }
        return true;
    }

    bool close() {
        PythonJson value = std::move(stack_.back().value);
        stack_.pop_back();
        return place(std::move(value));
    }

    std::vector<Frame> stack_;
    PythonJson root_;
};

PythonJson parse_python_json(std::string_view text) {
    PythonJsonBuilder builder;
    if (!nlohmann::json::sax_parse(text, &builder)) {
        throw std::invalid_argument("malformed JSON");
    }
    return builder.take();
}

namespace {

void dump_string(std::string& out, std::string_view text) {
    constexpr std::string_view hex = "0123456789abcdef";
    out.push_back('"');
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        switch (c) {
        case '"':
            out.append("\\\"");
            break;
        case '\\':
            out.append("\\\\");
            break;
        case '\n':
            out.append("\\n");
            break;
        case '\r':
            out.append("\\r");
            break;
        case '\t':
            out.append("\\t");
            break;
        case '\b':
            out.append("\\b");
            break;
        case '\f':
            out.append("\\f");
            break;
        default:
            if (byte < 0x20) {
                out.append("\\u00");
                out.push_back(hex[byte >> 4U]);
                out.push_back(hex[byte & 0xFU]);
            } else {
                out.push_back(c);
            }
        }
    }
    out.push_back('"');
}

// Python's float repr: the shortest round-trip digits, in positional notation when the decimal
// exponent is in [-4, 16) and in scientific notation with a signed exponent of at least two
// digits otherwise; integral positional values end in ".0".
void dump_float(std::string& out, double value) {
    std::array<char, 64> buffer{};
    const auto [end, error] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                                            std::chars_format::scientific);
    if (error != std::errc{}) { throw std::logic_error("float formatting failed"); }
    const std::string_view scientific(buffer.data(), static_cast<std::size_t>(end - buffer.data()));
    const auto e              = scientific.find('e');
    std::string_view mantissa = scientific.substr(0, e);
    const bool negative       = mantissa.front() == '-';
    if (negative) { mantissa.remove_prefix(1); }
    std::string digits;
    for (const char c : mantissa) {
        if (c != '.') { digits.push_back(c); }
    }
    // to_chars writes the exponent as a sign and at least two digits.
    std::string_view exponent_text = scientific.substr(e + 1);
    const bool negative_exponent   = exponent_text.front() == '-';
    exponent_text.remove_prefix(1);
    int exponent = 0;
    if (std::from_chars(exponent_text.data(), exponent_text.data() + exponent_text.size(), exponent)
            .ec != std::errc{}) {
        throw std::logic_error("float exponent formatting failed");
    }
    if (negative_exponent) { exponent = -exponent; }
    if (negative) { out.push_back('-'); }
    if (exponent >= -4 && exponent < 16) {
        const int point = exponent + 1;
        if (point <= 0) {
            out.append("0.");
            out.append(static_cast<std::size_t>(-point), '0');
            out.append(digits);
        } else if (static_cast<std::size_t>(point) >= digits.size()) {
            out.append(digits);
            out.append(static_cast<std::size_t>(point) - digits.size(), '0');
            out.append(".0");
        } else {
            out.append(digits, 0, static_cast<std::size_t>(point));
            out.push_back('.');
            out.append(digits, static_cast<std::size_t>(point));
        }
        return;
    }
    out.push_back(digits.front());
    if (digits.size() > 1) {
        out.push_back('.');
        out.append(digits, 1);
    }
    out.push_back('e');
    out.push_back(exponent < 0 ? '-' : '+');
    const int magnitude = exponent < 0 ? -exponent : exponent;
    if (magnitude < 10) { out.push_back('0'); }
    out.append(std::to_string(magnitude));
}

} // namespace

void dump_python_json(std::string& out, const PythonJson& value) {
    switch (value.kind_) {
    case PythonJson::Kind::Null:
        out.append("null");
        return;
    case PythonJson::Kind::Boolean:
        out.append(value.boolean_ ? "true" : "false");
        return;
    case PythonJson::Kind::Integer:
        out.append(value.text_);
        return;
    case PythonJson::Kind::Float:
        dump_float(out, value.float_);
        return;
    case PythonJson::Kind::String:
        dump_string(out, value.text_);
        return;
    case PythonJson::Kind::Array:
        out.push_back('[');
        for (std::size_t i = 0; i < value.items_.size(); ++i) {
            if (i != 0) { out.append(", "); }
            dump_python_json(out, value.items_[i]);
        }
        out.push_back(']');
        return;
    case PythonJson::Kind::Object:
        out.push_back('{');
        for (std::size_t i = 0; i < value.members_.size(); ++i) {
            if (i != 0) { out.append(", "); }
            dump_string(out, value.members_[i].first);
            out.append(": ");
            dump_python_json(out, value.members_[i].second);
        }
        out.push_back('}');
        return;
    }
}

std::string dump_python_json(const PythonJson& value) {
    std::string out;
    dump_python_json(out, value);
    return out;
}

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
