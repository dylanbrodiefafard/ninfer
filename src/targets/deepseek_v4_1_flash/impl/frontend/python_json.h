#pragma once

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal {

// A JSON value as Python's json.loads builds it, kept so that dump_python_json reproduces the
// text `encoding.py` renders with json.dumps(value, ensure_ascii=False): integers keep their
// exact decimal value, floats are IEEE doubles, objects keep their first-insertion key order
// with the last duplicate's value, as a Python dict does.
class PythonJson {
public:
    enum class Kind : unsigned char { Null, Boolean, Integer, Float, String, Array, Object };

    PythonJson() = default;
    [[nodiscard]] static PythonJson string(std::string value);
    [[nodiscard]] static PythonJson object();

    [[nodiscard]] Kind kind() const noexcept { return kind_; }

    // The UTF-8 value of a String.
    [[nodiscard]] const std::string& string_value() const noexcept { return text_; }

    [[nodiscard]] const std::vector<std::pair<std::string, PythonJson>>& members() const noexcept {
        return members_;
    }

    // The member named `key`, or nullptr. Objects only.
    [[nodiscard]] const PythonJson* find(std::string_view key) const noexcept;
    // Sets `key` in place when present and appends it otherwise, as dict assignment does.
    void set(const std::string& key, PythonJson value);
    // Removes `key` when present and returns its value; a Null value when absent.
    PythonJson erase(std::string_view key);

private:
    friend class PythonJsonBuilder;
    friend void dump_python_json(std::string& out, const PythonJson& value);

    Kind kind_    = Kind::Null;
    bool boolean_ = false;
    double float_ = 0.0;
    // An Integer's canonical decimal digits (with a leading '-' when negative) or a String's value.
    std::string text_;
    std::vector<PythonJson> items_;
    std::vector<std::pair<std::string, PythonJson>> members_;
};

// Parses strict JSON (RFC 8259). Throws std::invalid_argument for malformed text, including the
// lone UTF-16 surrogates, NaN/Infinity constants and out-of-range float literals (such as 1e400)
// that Python would accept, so every parsed float is finite.
[[nodiscard]] PythonJson parse_python_json(std::string_view text);

// Appends json.dumps(value, ensure_ascii=False) with its default ", " and ": " separators.
void dump_python_json(std::string& out, const PythonJson& value);
[[nodiscard]] std::string dump_python_json(const PythonJson& value);

} // namespace ninfer::targets::deepseek_v4_1_flash::frontend_internal
