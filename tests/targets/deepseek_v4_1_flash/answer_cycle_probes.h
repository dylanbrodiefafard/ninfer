#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <random>
#include <string>
#include <string_view>

namespace deepseek_tests {

enum class AnswerCycleExpectation { Ignore, DetectEarly, MayDetect };

struct AnswerCycleProbe {
    std::string_view name;
    AnswerCycleExpectation expectation;
    std::string text;
};

inline constexpr std::size_t kEarlyAnswerCycleDeadline = 1500;

// Synthetic recheck shapes shared by the public regression test and private offline evaluator.
[[nodiscard]] inline auto answer_cycle_probes() {
    using enum AnswerCycleExpectation;
    std::array probes{
        AnswerCycleProbe{"alternating announcement lines", DetectEarly, {}},
        AnswerCycleProbe{"alternating unbroken prose", DetectEarly, {}},
        AnswerCycleProbe{"rotating registers with invariant lines", DetectEarly, {}},
        AnswerCycleProbe{
            "shuffled register, alternating ending, one line per unit", DetectEarly, {}},
        AnswerCycleProbe{"numbered TODO list", Ignore, {}},
        AnswerCycleProbe{"increasing timestamp log", Ignore, {}},
        AnswerCycleProbe{"increasing timestamps with four detail lines", Ignore, {}},
        AnswerCycleProbe{"increasing timestamps with a long diagnostic block", Ignore, {}},
        AnswerCycleProbe{"alphabetic-batch checklist", MayDetect, {}},
        AnswerCycleProbe{"short inline counter", Ignore, {}},
    };
    std::array<int, 32> registers{};
    std::iota(registers.begin(), registers.end(), 0);
    std::mt19937 random(35);
    for (std::size_t i = 0; i < 300; ++i) {
        const auto slot = i % registers.size();
        if (slot == 0) { std::shuffle(registers.begin(), registers.end(), random); }
        const auto* ending      = i % 2 == 0 ? "Good." : "Fine.";
        const auto announcement = std::string("Let's write it and then score it. ") + ending;
        probes[0].text += announcement + "\n\n";
        probes[1].text += " " + announcement;
        probes[2].text += "Use `r" + std::to_string(i % 8) + "`.\nWrite.\nScore.\nDiff.\nDone.\n";
        probes[3].text += "I'll write it using `r" + std::to_string(registers[slot]) +
                          "`, then score it. " + ending + "\n";
        const auto number = std::to_string(1000 + i);
        probes[4].text +=
            number + ". [ ] Verify the output checksum, save the result and archive the report.\n";
        const auto event = "2026-12-17T00:00:00." + number.substr(1) +
                           "Z INFO readiness check passed; saving diagnostic summary\n";
        probes[5].text += event;
        probes[6].text +=
            event + "    Check status.\n    Read result.\n    Save result.\n    Done.\n";
        probes[7].text += event;
        for (int detail = 0; detail < 18; ++detail) {
            probes[7].text += "    Diagnostic: worker is ready; collection completed and the "
                              "result was archived.\n";
        }
        probes[8].text +=
            std::string("Batch ") + static_cast<char>('A' + i / 26) +
            static_cast<char>('A' + i % 26) +
            "\n- Check status.\n- Verify result.\n- Save report.\n- Archive report.\n";
        probes[9].text += "Counter: " + number + "; ";
    }
    return probes;
}

// A legitimate final answer: every finding is new, but its short field lines recur.
[[nodiscard]] inline std::string findings_report() {
    constexpr std::array subjects{"parser",   "scheduler", "row cache", "log writer",
                                  "importer", "exporter",  "installer", "monitor"};
    constexpr std::array defects{
        "drops the last record of a short batch", "keeps a stale handle after a restart",
        "rounds the reported duration down", "accepts an empty name without a warning"};
    std::string text = "{\n  \"findings\": [\n";
    for (std::size_t i = 0; i < 16; ++i) {
        text += std::string("    {\n      \"severity\": \"medium\",\n") +
                "      \"confidence\": \"high\",\n      \"status\": \"open\",\n" +
                "      \"description\": \"The " + subjects.at(i % subjects.size()) + " " +
                defects.at(i / 4) + ".\",\n      \"blocking\": false\n    }" +
                (i == 15 ? "\n" : ",\n");
    }
    return text + "  ]\n}";
}

} // namespace deepseek_tests
