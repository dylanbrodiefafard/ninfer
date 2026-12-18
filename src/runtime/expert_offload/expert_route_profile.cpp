#include "runtime/expert_offload/expert_route_profile.h"

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>

#include <fcntl.h>
#include <unistd.h>

namespace ninfer::runtime::expert_offload {

namespace {

// Writes `bytes` to a new file at `path` and fsyncs it, so a rename that publishes the file
// cannot survive a power loss with truncated contents.
void write_durably(const std::filesystem::path& path, const std::string& bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) { throw std::system_error(errno, std::generic_category(), "open temporary"); }
    std::size_t done = 0;
    int error        = 0;
    while (done < bytes.size()) {
        const ssize_t n = ::write(fd, bytes.data() + done, bytes.size() - done);
        if (n < 0 && errno == EINTR) { continue; }
        if (n <= 0) {
            error = n < 0 ? errno : EIO;
            break;
        }
        done += static_cast<std::size_t>(n);
    }
    if (error == 0 && ::fsync(fd) != 0) { error = errno; }
    if (::close(fd) != 0 && error == 0) { error = errno; }
    if (error != 0) { throw std::system_error(error, std::generic_category(), "write temporary"); }
}

} // namespace

std::filesystem::path reserve_expert_route_profile(const std::filesystem::path& stem) {
    if (stem.empty()) { return {}; }
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch());
    auto directory = stem.string() + '.' + std::to_string(seconds.count()) + "-XXXXXX";
    // Reserve a private namespace, not a placeholder in the collection glob. Only the
    // atomic rename of a complete snapshot publishes the JSON.
    if (::mkdtemp(directory.data()) == nullptr) {
        throw std::system_error(errno, std::generic_category(),
                                "reserve expert route profile beside '" + stem.string() + "'");
    }
    std::clog << "expert route profile: session snapshot directory " << directory << '\n';
    return directory;
}

namespace {

// The "movement" member of a snapshot (ExpertMovementTelemetry; docs/maintainer/
// qwen3.8-flash-next-adaptive-residency.md §17.4). Exchange kinds and served-from classes are
// named objects; locations is [layers][experts] of 0 (P), 1 (H), 2 (RAM).
void write_movement(std::ostream& out, const ExpertMovementTelemetry& movement,
                    const ExpertRouteProfileShape& shape) {
    constexpr std::array<const char*, 3> kKinds{"P-RAM", "H-RAM", "P-H"};
    constexpr std::array<const char*, 4> kEdges{"P->RAM", "RAM->P", "H->RAM", "RAM->H"};
    constexpr std::array<const char*, kExpertServedFromClasses> kClasses{"P", "mirror", "tail-flex",
                                                                         "H", "mapped"};
    if (movement.locations.size() != shape.layers * shape.experts) {
        throw std::invalid_argument("movement locations must hold one entry per record");
    }
    const auto object = [&out](const auto& names, const auto& values) {
        out << '{';
        for (std::size_t i = 0; i < names.size(); ++i) {
            out << (i == 0 ? "" : ",") << '"' << names[i] << "\":" << values[i];
        }
        out << '}';
    };
    const auto list = [&out](const std::vector<double>& values) {
        out << '[';
        for (std::size_t i = 0; i < values.size(); ++i) { out << (i == 0 ? "" : ",") << values[i]; }
        out << ']';
    };
    out << ",\"movement\":{\"mode\":\"adaptive\",\"gate_open\":"
        << (movement.gate_open ? "true" : "false") << ",\"epochs\":" << movement.epochs
        << ",\"commits\":" << movement.commits << ",\"dropped\":" << movement.dropped
        << ",\"hysteresis_stops\":" << movement.hysteresis_stops
        << ",\"cost_stops\":" << movement.cost_stops << ",\"guarded\":" << movement.guarded
        << ",\"claimed\":" << movement.claimed
        << ",\"gate_closed_epochs\":" << movement.gate_closed_epochs << ",\"started\":";
    object(kKinds, movement.started);
    out << ",\"completed\":";
    object(kKinds, movement.completed);
    out << ",\"copies\":";
    object(kEdges, movement.copies);
    out << ",\"bytes\":";
    object(kEdges, movement.bytes);
    out << ",\"recent_epochs\":[";
    for (std::size_t i = 0; i < movement.recent_epochs.size(); ++i) {
        const ExpertMovementEpoch& epoch = movement.recent_epochs[i];
        out << (i == 0 ? "" : ",") << "{\"rounds\":" << epoch.rounds << ",\"lookups\":";
        object(kClasses, epoch.lookups);
        out << ",\"exchanges\":";
        object(kKinds, epoch.exchanges);
        out << ",\"gate_open\":" << (epoch.gate_open ? "true" : "false")
            << ",\"cost_stops\":" << epoch.cost_stops << ",\"ram_flex\":";
        list(epoch.ram_flex);
        out << ",\"ram_mapped\":";
        list(epoch.ram_mapped);
        out << '}';
    }
    out << "],\"locations\":[";
    for (std::size_t layer = 0; layer < shape.layers; ++layer) {
        out << (layer == 0 ? "[" : ",[");
        for (std::size_t expert = 0; expert < shape.experts; ++expert) {
            out << (expert == 0 ? "" : ",")
                << static_cast<int>(movement.locations[layer * shape.experts + expert]);
        }
        out << ']';
    }
    out << "]}";
}

} // namespace

void write_expert_route_profile(const std::filesystem::path& directory, std::uint64_t sequence,
                                const ExpertRouteProfile& profile, double uptime_s) {
    const ExpertRouteProfileShape& shape = profile.shape;
    const bool explicit_keep             = !profile.source_ids.empty();
    std::size_t total                    = shape.layers * shape.experts;
    if (explicit_keep) {
        total = 0;
        for (const auto& layer : profile.source_ids) { total += layer.size(); }
    }
    if (shape.layers == 0 || shape.experts == 0 || shape.model_id.empty() ||
        shape.weights_id.empty() || profile.codecs.empty() ||
        total != profile.decode_lookups.size() ||
        (explicit_keep &&
         (profile.source_ids.size() != shape.layers || profile.checkpoint.empty() ||
          profile.expert_profile.empty() || profile.movement))) {
        throw std::invalid_argument(
            "expert route profile requires an identity, codecs and [layers, experts] counts");
    }
    double lookups = 0;
    double misses  = 0;
    for (const ExpertCodecLookups& codec : profile.codecs) {
        lookups += static_cast<double>(codec.lookups);
        misses += static_cast<double>(codec.misses);
    }
    const double hit_rate     = lookups == 0 ? 0 : 1 - misses / lookups;
    const double mb_per_round = profile.rounds == 0 ? 0
                                                    : static_cast<double>(profile.miss_bytes) /
                                                          static_cast<double>(profile.rounds) / 1e6;
    const auto unix_seconds   = std::chrono::duration_cast<std::chrono::seconds>(
                                    std::chrono::system_clock::now().time_since_epoch())
                                    .count();
    char name[64];
    std::snprintf(name, sizeof name, "routes-%06llu-%lld.json",
                  static_cast<unsigned long long>(sequence), static_cast<long long>(unix_seconds));
    const std::filesystem::path path = directory / name;
    // The temporary name depends only on the sequence, so a failed attempt cannot leave more than
    // one orphan, and the failure path removes it.
    const std::filesystem::path temporary =
        directory / ("." + std::to_string(sequence) + ".routes.tmp");
    try {
        std::ostringstream out;
        out << std::setprecision(17) << "{\"version\":1,\"identity\":{\"model_id\":\""
            << shape.model_id << "\",\"weights_id\":\"" << shape.weights_id << "\"}";
        if (explicit_keep) {
            out << ",\"checkpoint\":\"" << profile.checkpoint << "\",\"expert_profile\":\""
                << profile.expert_profile << '"';
        }
        if (profile.static_placement_digest) {
            out << ",\"static_placement_digest\":\"" << *profile.static_placement_digest << '"';
        }
        out << ",\"uptime_s\":" << uptime_s << ",\"rounds\":" << profile.rounds << ",\"codecs\":{";
        for (std::size_t codec = 0; codec < profile.codecs.size(); ++codec) {
            const ExpertCodecLookups& counts = profile.codecs[codec];
            out << (codec == 0 ? "" : ",") << '"' << counts.name
                << "\":{\"decode_lookups\":" << counts.lookups
                << ",\"decode_misses\":" << counts.misses << '}';
        }
        out << "},\"hit_rate\":" << hit_rate << ",\"miss_bytes\":" << profile.miss_bytes
            << ",\"decode_lookups\":[";
        std::size_t record = 0;
        for (std::size_t layer = 0; layer < shape.layers; ++layer) {
            if (layer != 0) { out << ','; }
            out << '[';
            const auto width = explicit_keep ? profile.source_ids[layer].size() : shape.experts;
            for (std::size_t expert = 0; expert < width; ++expert) {
                if (expert != 0) { out << ','; }
                out << profile.decode_lookups[record++];
            }
            out << ']';
        }
        out << ']';
        if (explicit_keep) {
            out << ",\"source_ids\":[";
            for (std::size_t layer = 0; layer < shape.layers; ++layer) {
                out << (layer == 0 ? "[" : ",[");
                const auto& ids = profile.source_ids[layer];
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    out << (i == 0 ? "" : ",") << ids[i];
                }
                out << ']';
            }
            out << ']';
        }
        if (profile.movement) { write_movement(out, *profile.movement, shape); }
        out << "}\n";
        write_durably(temporary, out.str());
        std::filesystem::rename(temporary, path);
    } catch (const std::exception& error) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw std::runtime_error("expert route profile '" + path.string() + "': " + error.what());
    }
    std::clog << "expert route profile: decode hit rate=" << hit_rate * 100
              << "% miss MB/round=" << mb_per_round << " rounds=" << profile.rounds << '\n';
}

} // namespace ninfer::runtime::expert_offload
