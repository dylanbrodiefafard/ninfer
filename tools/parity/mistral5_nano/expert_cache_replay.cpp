// Replays recorded expert routes through cache policies for the helper mode of Mistral 5 Nano
// (plans/mistral5-nano-helper.md, Section 3.3). CPU only.
//
//   ninfer_mistral5_expert_cache_replay synthesize OUT [--tokens N] [--off SHARE] [--seed S]
//   [--load L]
//   ninfer_mistral5_expert_cache_replay replay TRACE... [options]
//   ninfer_mistral5_expert_cache_replay replay --groups traces.jsonl [--half fit|held-out]
//   [options]
//
// A trace is what NINFER_EXPERT_ROUTE_TRACE writes: per MoE call a 16-byte header (U64 nanoseconds,
// U16 routed layer, U16 columns, U32 held copy slots) and ten U16 expert ids per column. A round is
// the 28 trunk layers in order; the calls of layer 28 before it are its draft steps, the last of
// which has one column per chat.
//
// A TRACE given by its file name must hold one request. With --groups, the test program's list of
// request groups cuts the server's one trace: a group ran with chats of one half only, and a group
// of one chat at a time also separates by chat. The interval resamples these units, chats or whole
// groups, never pieces of one. The test program can run a chat in several groups and, when a kind
// has too few, repeat it as NAME/1; units that share a chat count as one. Groups of different
// numbers of chats at once are reported apart. Policies are chosen on the half "fit" and reported
// on "held-out", so a placement by recorded counts (--counts fit) is refused for the half it comes
// from, as is a
// --counts file that is replayed.
//
// The replay classifies every distinct routed record of a layer as local (home or copy on the
// primary), read from host RAM, or computed by the helper, and prices the round with the layer
// model of the plan's Section 3.7. The times are derived constants, not measurements of this
// machine, so the comparison between policies is firmer than any absolute number.
//
// The policy under test is the product's class (runtime/expert_cache_policy.h). The others are:
//   ratio-R     the product's class with the fixed repeat_ratio R in place of the fitted weights;
//               R is chosen on the half "fit"
//   value+empty, ratio-R+empty   the same, but background copies of tail records only fill empty
//               slots and never displace a copy
//   layers      value with mirrors of every helper record, weighed by their layer's wait for the
//               helper: the server's --expert-mirrors any
//   none        homes only
//   static      the slots hold the records that are most valuable by the starting counts, for ever
//   recency     one least-recently-used order; tail reads always enter, mirrors as copies allow
//   counts      the product's class with equal savings for both classes and no transfer cost
//   flash       the product's class with Flash-Next's tail weight, 10 at one chat to 1 at eight
//   flash-rule  Flash-Next's whole rule: halved integer counts, GCLOCK admission of tail reads with
//               a frequency filter from two chats on, one refill per round without a miss, mirrors
//               from their second counted use
//   foresight   keeps what is used again soonest per microsecond saved, with free and unlimited
//               copies. A reference that knows the future, not a strict bound for the time.
//   tail-bound  Belady's rule with bypass on the tail alone, over all slots and starting with the
//               records needed first. No policy moves fewer tail records from host RAM, counting
//               reads and background copies together; its time means nothing.

#include "targets/mistral5/impl/runtime/expert_cache_policy.h"
#include "targets/mistral5_nano/impl/expert_placement_prior.h"

#define NINFER_QWEN4_LEAF_NS qwen3_8_flash_next
#include "targets/qwen4/impl/runtime/flex_value.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace ninfer::targets::mistral5;
using ninfer::targets::qwen3_8_flash_next::flex_tail_weight;

constexpr std::int32_t kLayers = 28, kExperts = 512, kTopK = 10, kRecords = kLayers * kExperts;
constexpr std::int32_t kSlotsPerExtent = 45, kExtents = 96;
constexpr std::int32_t kNever = std::numeric_limits<std::int32_t>::max();

struct CallHeader {
    std::uint64_t nanoseconds;
    std::uint16_t layer;
    std::uint16_t columns;
    std::uint32_t held_copy_slots;
};

static_assert(sizeof(CallHeader) == 16);

struct Round {
    std::int32_t columns = 0;
    std::int32_t chats   = 0;
    std::int32_t drafts  = 0;
    std::vector<std::int32_t> ids; // [kTopK, columns] per layer
    std::uint64_t nanoseconds = 0; // of its first layer
};

// Rounds that one server ran one after the other, and the independent unit each belongs to.
struct Case {
    std::string name;
    std::vector<Round> rounds;
    std::vector<std::int32_t> unit; // per round
    // Per unit the names of its chats.
    std::vector<std::set<std::string>> units;
};

// Numbers the units of all cases together, those that share a chat as one, and returns how many
// there are.
std::int32_t join_units(std::vector<Case>& cases) {
    std::vector<std::set<std::string>> joined;
    for (const Case& one : cases) {
        for (std::set<std::string> chats : one.units) {
            std::erase_if(joined, [&](const std::set<std::string>& other) {
                const bool shared = std::ranges::any_of(
                    other, [&](const std::string& chat) { return chats.contains(chat); });
                if (shared) { chats.insert(other.begin(), other.end()); }
                return shared;
            });
            joined.push_back(std::move(chats));
        }
    }
    for (Case& one : cases) {
        for (std::int32_t& unit : one.unit) {
            const std::string& chat = *one.units[static_cast<std::size_t>(unit)].begin();
            unit                    = static_cast<std::int32_t>(
                std::ranges::find_if(joined,
                                     [&](const auto& chats) { return chats.contains(chat); }) -
                joined.begin());
        }
    }
    return static_cast<std::int32_t>(joined.size());
}

// --- Traces -------------------------------------------------------------------------------------

// The complete rounds that began within [from, to].
std::vector<Round> read_trace(const std::string& path, std::uint64_t from = 0,
                              std::uint64_t to = std::numeric_limits<std::uint64_t>::max()) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path); }
    std::vector<Round> rounds;
    Round open;
    std::int32_t next_layer = 0, chats = 0;
    std::int64_t cut = 0;
    std::vector<std::uint16_t> ids;
    CallHeader header{};
    while (file.read(reinterpret_cast<char*>(&header), sizeof(header))) {
        ids.resize(std::size_t{header.columns} * kTopK);
        if (!file.read(reinterpret_cast<char*>(ids.data()),
                       static_cast<std::streamsize>(ids.size() * sizeof(std::uint16_t)))) {
            // The server stopped while it wrote.
            next_layer = std::max(next_layer, 1);
            break;
        }
        if (header.columns == 0 || header.layer > kLayers ||
            std::ranges::any_of(ids, [](std::uint16_t e) { return e >= kExperts; })) {
            throw std::runtime_error(path + ": not a route trace");
        }
        if (header.nanoseconds < from || header.nanoseconds > to) { continue; }
        if (header.layer == kLayers) {
            chats = header.columns;
            continue;
        }
        if (header.layer != next_layer || (next_layer > 0 && header.columns != open.columns)) {
            // A failed round: start again at the next first layer.
            ++cut;
            next_layer = 0;
            open.ids.clear();
            if (header.layer != 0) { continue; }
        }
        if (header.layer == 0) { open.nanoseconds = header.nanoseconds; }
        open.columns = header.columns;
        open.ids.insert(open.ids.end(), ids.begin(), ids.end());
        if (++next_layer < kLayers) { continue; }
        const bool drafted = chats > 0 && open.columns % chats == 0;
        open.chats         = drafted ? chats : open.columns;
        open.drafts        = open.columns / open.chats - 1;
        rounds.push_back(std::move(open));
        open       = {};
        next_layer = 0;
        chats      = 0;
    }
    cut += next_layer > 0 ? 1 : 0;
    if (cut != 0) {
        std::fprintf(stderr, "%s: %lld incomplete rounds left out\n", path.c_str(),
                     static_cast<long long>(cut));
    }
    return rounds;
}

// The cases' requests as a server with `lanes` lanes would batch them: each lane runs one request
// after the other, so a request never runs beside itself; of several runs of a chat the first
// counts. Ends when a lane finds no request left. The lanes share every round, so the result is one
// unit.
Case combine(const std::vector<Case>& cases, std::int32_t lanes) {
    std::vector<std::vector<const Round*>> requests;
    std::set<std::string> names;
    for (const Case& one : cases) {
        // Each unit's request, or none for a chat that is in already.
        std::vector<std::optional<std::size_t>> request;
        for (const std::set<std::string>& chats : one.units) {
            request.emplace_back();
            if (!names.insert(*chats.begin()).second) { continue; }
            request.back() = requests.size();
            requests.emplace_back();
        }
        for (std::size_t i = 0; i < one.rounds.size(); ++i) {
            if (one.rounds[i].chats != 1) {
                throw std::runtime_error("--combine needs requests that ran alone: " + one.name);
            }
            if (const auto to = request[static_cast<std::size_t>(one.unit[i])]) {
                requests[*to].push_back(&one.rounds[i]);
            }
        }
    }
    if (requests.size() < static_cast<std::size_t>(lanes)) {
        throw std::runtime_error("--combine needs at least as many requests as chats");
    }
    Case result{.name = "combined", .rounds = {}, .unit = {}, .units = {{"combined"}}};
    std::vector<std::pair<std::size_t, std::size_t>> at; // each lane's request and round
    std::size_t next = 0;
    for (std::int32_t lane = 0; lane < lanes; ++lane) { at.emplace_back(next++, 0); }
    for (;;) {
        std::vector<const Round*> in;
        for (auto& [request, round] : at) {
            while (round == requests[request].size()) {
                if (next == requests.size()) { return result; }
                request = next++;
                round   = 0;
            }
            in.push_back(requests[request][round++]);
        }
        Round out;
        out.chats = lanes;
        for (const Round* one : in) {
            out.columns += one->columns;
            out.drafts = std::max(out.drafts, one->drafts);
        }
        out.ids.reserve(static_cast<std::size_t>(out.columns) * kTopK * kLayers);
        for (std::int32_t l = 0; l < kLayers; ++l) {
            for (const Round* one : in) {
                const auto per = static_cast<std::ptrdiff_t>(one->columns) * kTopK;
                out.ids.insert(out.ids.end(), one->ids.begin() + l * per,
                               one->ids.begin() + (l + 1) * per);
            }
        }
        result.rounds.push_back(std::move(out));
        result.unit.push_back(0);
    }
}

// What of the test program's groups to replay; an empty or zero field takes all.
struct Selection {
    std::string groups; // traces.jsonl
    std::string half = "held-out";
    std::string kind;
    std::int32_t chats = 0;
};

// One line of traces.jsonl per group: key, kind, chats at once, half, routes, started_ns, ended_ns
// and its replies with chat, started_ns and ended_ns. A line with "error" is a failed attempt, a
// later line with the same key replaces it.
std::vector<nlohmann::json> read_groups(const Selection& selection) {
    std::ifstream file(selection.groups);
    if (!file) { throw std::runtime_error("cannot open " + selection.groups); }
    std::map<std::string, nlohmann::json> rows;
    for (std::string line; std::getline(file, line);) {
        nlohmann::json row = nlohmann::json::parse(line, nullptr, false);
        if (!row.is_object() || !row.contains("key")) { continue; }
        const std::string key = row.at("key");
        rows[key]             = std::move(row);
    }
    std::vector<nlohmann::json> groups;
    for (auto& [key, row] : rows) {
        if (row.contains("error") || row.at("half") != selection.half ||
            (!selection.kind.empty() && row.at("kind") != selection.kind) ||
            (selection.chats != 0 && row.at("chats") != selection.chats)) {
            continue;
        }
        groups.push_back(std::move(row));
    }
    if (groups.empty()) { throw std::runtime_error(selection.groups + ": no such group"); }
    return groups;
}

// The chat's name without the number of a repetition, "/1" and up.
std::string chat_name(const std::string& chat) {
    const std::size_t slash = chat.rfind('/');
    const bool repeated     = slash != std::string::npos && slash + 1 < chat.size() &&
                              chat.find_first_not_of("0123456789", slash + 1) == std::string::npos;
    return repeated ? chat.substr(0, slash) : chat;
}

Case read_group(const nlohmann::json& group) {
    Case result{.name = group.at("key"), .rounds = {}, .unit = {}, .units = {}};
    result.rounds = read_trace(group.at("routes"), group.at("started_ns"), group.at("ended_ns"));
    result.unit.assign(result.rounds.size(), 0);
    if (group.at("chats") != 1) {
        result.units.push_back({result.name}); // the group itself, should no reply be listed
        for (const nlohmann::json& reply : group.at("replies")) {
            result.units[0].insert(chat_name(reply.at("chat")));
        }
        return result;
    }
    // One request at a time: a round belongs to the chat whose reply was running.
    std::map<std::string, std::int32_t> chats;

    struct Reply {
        std::uint64_t start, end;
        std::int32_t unit;
    };

    std::vector<Reply> replies;
    for (const nlohmann::json& reply : group.at("replies")) {
        const auto [chat, fresh] =
            chats.try_emplace(chat_name(reply.at("chat")), static_cast<std::int32_t>(chats.size()));
        if (fresh) { result.units.push_back({chat->first}); }
        replies.push_back({reply.at("started_ns"), reply.at("ended_ns"), chat->second});
    }
    std::vector<Round> kept;
    result.unit.clear();
    for (Round& round : result.rounds) {
        const auto reply = std::ranges::find_if(replies, [&](const Reply& one) {
            return one.start <= round.nanoseconds && round.nanoseconds <= one.end;
        });
        if (reply == replies.end()) { continue; }
        kept.push_back(std::move(round));
        result.unit.push_back(reply->unit);
    }
    result.rounds = std::move(kept);
    return result;
}

// Single-chat rounds without drafts. Every 400 to 2,000 tokens the chat changes its topic; a topic
// routes a share `off` of its columns by its own random order of the layer's experts and the rest
// by the compiled counts. Neighbouring tokens repeat a route with probability `repeat`.
// With a `load` other than 0 there is one topic for the whole trace, whose order depends on the
// load alone: chats of one load share it, whatever their seeds.
// Invented numbers: they exercise the program and say nothing about Nano's traffic.
void synthesize(const std::string& path, std::int64_t tokens, double off, double repeat,
                std::uint64_t seed, std::uint64_t load) {
    std::ofstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot create " + path); }
    std::mt19937_64 random(seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    std::vector<std::discrete_distribution<std::int32_t>> counted;
    for (std::int32_t l = 0; l < kLayers; ++l) {
        const auto* first = ninfer::targets::mistral5_nano::kExpertRouteCounts.data() +
                            std::size_t{kExperts} * static_cast<std::size_t>(l);
        counted.emplace_back(first, first + kExperts);
    }
    const std::size_t topics = load == 0 ? 12 : 1;
    std::mt19937_64 of_load(load);
    std::vector<std::vector<std::int32_t>> order(topics * kLayers);
    for (auto& permutation : order) {
        permutation.resize(kExperts);
        std::iota(permutation.begin(), permutation.end(), 0);
        std::ranges::shuffle(permutation, load == 0 ? random : of_load);
    }
    std::vector<std::array<std::uint16_t, kTopK>> previous(kLayers);
    std::size_t topic = 0;
    std::int64_t left = 0;
    for (std::int64_t token = 0; token < tokens; ++token) {
        if (left-- <= 0) {
            topic = random() % topics;
            left  = 400 + static_cast<std::int64_t>(random() % 1600);
        }
        for (std::int32_t l = 0; l < kLayers; ++l) {
            const auto layer = static_cast<std::size_t>(l);
            std::array<std::uint16_t, kTopK> routed{};
            for (std::size_t k = 0; k < kTopK; ++k) {
                std::int32_t expert = 0;
                do {
                    if (token > 0 && uniform(random) < repeat) {
                        expert = previous[layer][random() % kTopK];
                    } else {
                        expert = counted[layer](random);
                        if (uniform(random) < off) {
                            expert =
                                order[topic * kLayers + layer][static_cast<std::size_t>(expert)];
                        }
                    }
                } while (std::find(routed.begin(), routed.begin() + static_cast<std::ptrdiff_t>(k),
                                   expert) != routed.begin() + static_cast<std::ptrdiff_t>(k));
                routed[k] = static_cast<std::uint16_t>(expert);
            }
            previous[layer] = routed;
            const CallHeader header{.nanoseconds = static_cast<std::uint64_t>(token) * 7'000'000,
                                    .layer       = static_cast<std::uint16_t>(l),
                                    .columns     = 1,
                                    .held_copy_slots = 0};
            file.write(reinterpret_cast<const char*>(&header), sizeof(header));
            file.write(reinterpret_cast<const char*>(routed.data()), sizeof(routed));
        }
    }
    if (!file) { throw std::runtime_error("cannot write " + path); }
}

// --- The machine --------------------------------------------------------------------------------

struct Options {
    std::int32_t primary_homes = 1982; // trunk records at home on the primary
    std::int32_t helper_homes  = 9637;
    std::int32_t host_copies   = 2570;
    std::int32_t combine       = 1;
    bool slow_exchange         = false;
    // "compiled", "fit" (the groups of that half) or a trace: whose use counts place the homes.
    std::string counts = "compiled";
    Selection selection;
    std::vector<std::int32_t> free_extents{84, 57, 38, 19, 0};
    bool jump = false;
    ExpertCacheConfig cache{.layers           = kLayers,
                            .experts          = kExperts,
                            .extents          = kExtents,
                            .slots_per_extent = kSlotsPerExtent};
    ExpertSavings savings;
};

// The plan's layer model, Section 3.7, in microseconds.
struct LayerModel {
    double exchange_first = 17.0, exchange_column = 1.0;
    // The primary's own work beside the exchange.
    static constexpr double kWindow = 65.0;

    [[nodiscard]] static double primary(std::int32_t experts) { return 20.0 + 2.0 * experts; }

    [[nodiscard]] double helper_part(std::int32_t columns, std::int32_t experts) const {
        return experts == 0 ? 0.0
                            : exchange_first + exchange_column * (columns - 1) + 14.0 +
                                  5.3 * experts - kWindow;
    }

    [[nodiscard]] double layer(std::int32_t columns, std::int32_t local, std::int32_t ram,
                               std::int32_t helper) const {
        double time = std::max(primary(local + ram), helper_part(columns, helper));
        if (ram > 0) { time = std::max(time, 257.0 * ram - kWindow / 2); }
        return time;
    }

    // Everything outside the routed experts: up to 0.7 ms for sixteen chats, 0.58 ms per draft.
    [[nodiscard]] static double outside(const Round& round) {
        return 5150.0 + 700.0 * (round.chats - 1) / 15.0 + 580.0 * round.drafts;
    }

    // Tokens per chat and round, the plan's yields; a third draft adds what the second did, halved.
    [[nodiscard]] static double tokens(const Round& round) {
        constexpr std::array<double, 4> kYield{1.0, 1.72, 2.27, 2.55};
        return kYield[static_cast<std::size_t>(std::min(round.drafts, 3))] * round.chats;
    }
};

// Records copied from host RAM in the background.
struct Copies {
    std::int64_t tail = 0, mirror = 0;
};

// One round's distinct records per layer, and for each the next round that routes it.
struct Uses {
    std::vector<std::int32_t> record, next;
    std::array<std::size_t, kLayers + 1> first{};
};

std::vector<Uses> distinct_uses(const std::vector<Round>& rounds) {
    std::vector<Uses> uses(rounds.size());
    std::vector<std::int32_t> seen(kRecords, kNever), next(kRecords, kNever);
    for (std::size_t i = rounds.size(); i-- > 0;) {
        const auto now        = static_cast<std::int32_t>(i);
        const std::size_t per = rounds[i].ids.size() / kLayers;
        for (std::int32_t l = 0; l < kLayers; ++l) {
            const auto layer     = static_cast<std::size_t>(l);
            uses[i].first[layer] = uses[i].record.size();
            for (std::size_t k = 0; k < per; ++k) {
                const std::int32_t r = l * kExperts + rounds[i].ids[layer * per + k];
                if (seen[static_cast<std::size_t>(r)] == now) { continue; }
                seen[static_cast<std::size_t>(r)] = now;
                uses[i].record.push_back(r);
                uses[i].next.push_back(next[static_cast<std::size_t>(r)]);
                next[static_cast<std::size_t>(r)] = now;
            }
        }
        uses[i].first[kLayers] = uses[i].record.size();
    }
    return uses;
}

// The share of columns that route to each record.
std::vector<double> column_rates(const Options& options) {
    std::vector<double> rates(kRecords, 0.0);
    if (options.counts == "compiled") {
        const auto& counts = ninfer::targets::mistral5_nano::kExpertRouteCounts;
        for (std::size_t l = 0; l < kLayers; ++l) {
            const auto* first = counts.data() + l * kExperts;
            const double sum  = std::accumulate(first, first + kExperts, 0.0);
            for (std::size_t e = 0; e < kExperts; ++e) {
                rates[l * kExperts + e] = std::min(1.0, kTopK * first[e] / sum);
            }
        }
        return rates;
    }
    double columns   = 0.0;
    const auto count = [&](const std::vector<Round>& rounds) {
        for (const Round& round : rounds) {
            columns += round.columns;
            const std::size_t per = round.ids.size() / kLayers;
            for (std::size_t i = 0; i < round.ids.size(); ++i) {
                rates[i / per * kExperts + static_cast<std::size_t>(round.ids[i])] += 1.0;
            }
        }
    };
    if (options.counts == "fit") {
        for (const nlohmann::json& group :
             read_groups({.groups = options.selection.groups, .half = "fit", .kind = {}})) {
            count(read_group(group).rounds);
        }
    } else {
        count(read_trace(options.counts));
    }
    if (columns == 0.0) { throw std::runtime_error("--counts: no complete round"); }
    for (double& rate : rates) { rate /= columns; }
    return rates;
}

// The simplest placement: records by rate, the primary's first, then the helper's, then the tail.
// The product's planner also balances the layers.
ExpertPlacement place(const std::vector<double>& rates, const Options& options) {
    std::vector<std::int32_t> rank(kRecords);
    std::iota(rank.begin(), rank.end(), 0);
    std::ranges::stable_sort(rank, [&](std::int32_t a, std::int32_t b) {
        return rates[static_cast<std::size_t>(a)] > rates[static_cast<std::size_t>(b)];
    });
    ExpertPlacement placement;
    placement.home.assign(kRecords, ExpertHome::Host);
    placement.host_copy.assign(kRecords, false);
    for (std::int32_t i = 0; i < kRecords; ++i) {
        const auto r = static_cast<std::size_t>(rank[static_cast<std::size_t>(i)]);
        if (i < options.primary_homes) {
            placement.home[r] = ExpertHome::Primary;
        } else if (i < options.primary_homes + options.helper_homes) {
            placement.home[r]      = ExpertHome::Helper0;
            placement.host_copy[r] = i < options.primary_homes + options.host_copies;
        }
    }
    return placement;
}

// --- Policies -----------------------------------------------------------------------------------

struct Setup {
    ExpertPlacement placement;
    std::vector<double> rates;
    Options options;
    std::int32_t chats = 1;
};

class Arm {
public:
    explicit Arm(const Setup& setup) : setup_(setup) {}

    virtual ~Arm()             = default;
    Arm(const Arm&)            = delete;
    Arm& operator=(const Arm&) = delete;

    [[nodiscard]] virtual bool resident(std::int32_t record) const = 0;

    // Layer `layer` routes `ids`, before any of its records is read.
    virtual void begin_layer(std::int32_t /*layer*/, std::span<const std::int32_t> /*ids*/) {}

    // The round reads a tail record from host RAM.
    virtual void read_tail(std::int32_t record) = 0;

    // A layer has run; `records` are its distinct records.
    virtual void end_layer(std::span<const std::int32_t> /*records*/) {}

    // After the round, whose layers waited so long for the helper; returns the background copies it
    // started.
    virtual Copies settle(const Round& round, const Uses& uses,
                          std::span<const float> /*waits_us*/) = 0;
    // The KV pool leaves `extents` extents to the cache.
    virtual void set_free_extents(std::int32_t extents) = 0;

protected:
    [[nodiscard]] ExpertHome home(std::int32_t record) const {
        return setup_.placement.home[static_cast<std::size_t>(record)];
    }

    [[nodiscard]] bool copyable(std::int32_t record) const {
        return home(record) == ExpertHome::Host ||
               (home(record) != ExpertHome::Primary &&
                setup_.placement.host_copy[static_cast<std::size_t>(record)]);
    }

    [[nodiscard]] std::int32_t capacity(std::int32_t extents) const {
        return setup_.options.cache.fixed_slots + extents * kSlotsPerExtent;
    }

    // Without the slots every rule that serves reads on demand must keep empty.
    [[nodiscard]] std::int32_t demand_capacity(std::int32_t extents) const {
        return capacity(extents) - setup_.options.cache.ready_slots;
    }

    const Setup& setup_;
};

class NoCache : public Arm {
public:
    using Arm::Arm;

    [[nodiscard]] bool resident(std::int32_t /*record*/) const override { return false; }

    void read_tail(std::int32_t /*record*/) override {}

    Copies settle(const Round& /*round*/, const Uses& /*uses*/,
                  std::span<const float> /*waits_us*/) override {
        return {};
    }

    void set_free_extents(std::int32_t /*extents*/) override {}
};

class StaticCache : public Arm {
public:
    explicit StaticCache(const Setup& setup) : Arm(setup), position_(kRecords, kNever) {
        const ExpertSavings& savings = setup.options.savings;
        const std::size_t band       = expert_band(setup.options.cache.start_columns);
        std::vector<double> value(kRecords, 0.0);
        std::vector<std::int32_t> rank;
        for (std::int32_t r = 0; r < kRecords; ++r) {
            if (!copyable(r)) { continue; }
            const auto i = static_cast<std::size_t>(r);
            value[i]     = setup.rates[i] * savings.us[static_cast<std::size_t>(home(r))][band];
            rank.push_back(r);
        }
        std::ranges::stable_sort(rank, [&](std::int32_t a, std::int32_t b) {
            return value[static_cast<std::size_t>(a)] > value[static_cast<std::size_t>(b)];
        });
        for (std::size_t i = 0; i < rank.size(); ++i) {
            position_[static_cast<std::size_t>(rank[i])] = static_cast<std::int32_t>(i);
        }
    }

    [[nodiscard]] bool resident(std::int32_t record) const override {
        return position_[static_cast<std::size_t>(record)] < capacity_;
    }

    void read_tail(std::int32_t /*record*/) override {}

    Copies settle(const Round& /*round*/, const Uses& /*uses*/,
                  std::span<const float> /*waits_us*/) override {
        return {};
    }

    void set_free_extents(std::int32_t extents) override { capacity_ = capacity(extents); }

private:
    std::vector<std::int32_t> position_;
    std::int32_t capacity_ = 0;
};

// The product's class, with savings and parameters of the caller's choice.
class PolicyCache : public Arm {
public:
    PolicyCache(const Setup& setup, const ExpertCacheConfig& config, const ExpertSavings& savings)
        : Arm(setup), policy_(config, setup.placement, savings, setup.rates) {}

    // Whether the primary computes it from a slot.
    [[nodiscard]] bool resident(std::int32_t record) const override {
        return policy_.slot_of(record) >= 0 &&
               (home(record) == ExpertHome::Host || policy_.mirror_computes(record));
    }

    void begin_layer(std::int32_t layer, std::span<const std::int32_t> ids) override {
        policy_.begin_layer(layer, ids);
    }

    void read_tail(std::int32_t record) override {
        static_cast<void>(policy_.claim_demand(record));
    }

    Copies settle(const Round& round, const Uses& /*uses*/,
                  std::span<const float> waits_us) override {
        // A copy takes 0.26 ms and a round several, so it has always finished by the next boundary.
        for (const CacheFill& fill : fills_) { policy_.fill_done(fill.slot); }
        fills_ =
            policy_
                .settle({.columns = round.columns, .expert_ids = round.ids, .waits_us = waits_us},
                        kExtents)
                .fills;
        Copies copies;
        for (const CacheFill& fill : fills_) {
            ++(home(fill.record) == ExpertHome::Host ? copies.tail : copies.mirror);
        }
        return copies;
    }

    void set_free_extents(std::int32_t extents) override {
        std::vector<std::int32_t> taken, returned;
        for (std::int32_t x = 0; x < kExtents; ++x) {
            const bool held = x >= kExtents - extents;
            if (held == policy_.extent_held(x)) { continue; }
            (held ? returned : taken).push_back(x);
        }
        if (!taken.empty()) {
            for (const CacheFill& gone : policy_.reclaim(taken).cancelled) {
                std::erase(fills_, gone);
            }
        }
        if (!returned.empty()) { policy_.give_back(returned); }
        if (!warm_) {
            warm_ = true;
            for (const CacheFill& fill : policy_.plan_fills(kRecords).fills) {
                policy_.fill_done(fill.slot);
            }
        }
    }

private:
    ExpertCachePolicy policy_;
    std::vector<CacheFill> fills_;
    bool warm_ = false;
};

class RecencyCache : public Arm {
public:
    explicit RecencyCache(const Setup& setup) : Arm(setup), where_(kRecords, order_.end()) {}

    [[nodiscard]] bool resident(std::int32_t record) const override {
        return where_[static_cast<std::size_t>(record)] != order_.end();
    }

    void read_tail(std::int32_t record) override {
        enter(record);
        read_ = true;
    }

    Copies settle(const Round& /*round*/, const Uses& uses,
                  std::span<const float> /*waits_us*/) override {
        std::int64_t room =
            read_ ? setup_.options.cache.fills_after_reads : setup_.options.cache.fills_after_quiet;
        read_ = false;
        Copies copies;
        for (const std::int32_t record : uses.record) {
            if (resident(record)) {
                const auto r = static_cast<std::size_t>(record);
                order_.splice(order_.end(), order_, where_[r]);
            } else if (copyable(record) && home(record) != ExpertHome::Host && room > 0) {
                enter(record);
                --room;
                ++copies.mirror;
            }
        }
        return copies;
    }

    void set_free_extents(std::int32_t extents) override {
        capacity_ = static_cast<std::size_t>(demand_capacity(extents));
        if (order_.empty()) {
            // Warm: the most used records are the most recent.
            std::vector<std::int32_t> rank;
            for (std::int32_t r = 0; r < kRecords; ++r) {
                if (copyable(r)) { rank.push_back(r); }
            }
            std::ranges::stable_sort(rank, [&](std::int32_t a, std::int32_t b) {
                return setup_.rates[static_cast<std::size_t>(a)] <
                       setup_.rates[static_cast<std::size_t>(b)];
            });
            for (const std::int32_t r : rank) { enter(r); }
        }
        while (order_.size() > capacity_) { leave(); }
    }

private:
    void enter(std::int32_t record) {
        if (order_.size() >= capacity_) { leave(); }
        where_[static_cast<std::size_t>(record)] = order_.insert(order_.end(), record);
    }

    void leave() {
        where_[static_cast<std::size_t>(order_.front())] = order_.end();
        order_.pop_front();
    }

    std::list<std::int32_t> order_; // least recently used first
    std::vector<std::list<std::int32_t>::iterator> where_;
    std::size_t capacity_ = 0;
    bool read_            = false;
};

// Flash-Next's flex slots (ops::moe_expert_cache_admit and ..._refill_select with the qwen4
// residency's constants), restated on the host.
class FlashRule : public Arm {
public:
    explicit FlashRule(const Setup& setup)
        : Arm(setup), slot_(kRecords, -1), count_(kRecords, 0),
          weight_(flex_tail_weight(setup.chats)), filter_(setup.chats >= 2) {}

    [[nodiscard]] bool resident(std::int32_t record) const override {
        return slot_[static_cast<std::size_t>(record)] >= 0;
    }

    void read_tail(std::int32_t record) override {
        missed_ = true;
        reads_.push_back(record);
    }

    // The device admits after every layer, in ascending expert number, and protects only the
    // layer's own records: an admission can evict one that a later layer reads.
    void end_layer(std::span<const std::int32_t> records) override {
        used_.insert(records.begin(), records.end());
        for (const std::int32_t record : records) {
            if (!copyable(record)) { continue; }
            const auto r = static_cast<std::size_t>(record);
            ++count_[r];
            if (home(record) != ExpertHome::Host) { continue; }
            if (slot_[r] >= 0) {
                std::int32_t& referenced = referenced_[static_cast<std::size_t>(slot_[r])];
                referenced               = std::min(referenced + 1, kReferenceLimit);
            }
            // The period counts every slot of the pool, those lent to the KV cache included.
            if (++lookups_ >= kHalvingSlots * capacity(kExtents)) {
                for (std::int64_t& count : count_) { count /= 2; }
                lookups_ = 0;
            }
        }
        std::ranges::sort(reads_);
        for (const std::int32_t record : reads_) { admit(record); }
        reads_.clear();
        used_.clear();
    }

    Copies settle(const Round& /*round*/, const Uses& /*uses*/,
                  std::span<const float> /*waits_us*/) override {
        return std::exchange(missed_, false) ? Copies{} : refill_one();
    }

    void set_free_extents(std::int32_t extents) override {
        const std::int32_t slots = demand_capacity(extents);
        for (std::int32_t s = slots; s < capacity_; ++s) {
            const std::int32_t owner = owner_[static_cast<std::size_t>(s)];
            if (owner >= 0) { slot_[static_cast<std::size_t>(owner)] = -1; }
        }
        // Slot 0 is the last one KV takes, so the numbering is the reverse of the product's.
        owner_.resize(static_cast<std::size_t>(slots), -1);
        referenced_.resize(static_cast<std::size_t>(slots), 0);
        const bool first = capacity_ == 0;
        capacity_        = slots;
        hand_            = std::min(hand_, slots - 1);
        if (first) { warm(); }
    }

private:
    static constexpr std::int32_t kReferenceLimit   = 8;
    static constexpr std::int64_t kHalvingSlots     = 8;
    static constexpr std::int64_t kMirrorAdmitCount = 2;

    [[nodiscard]] std::int64_t value(std::int32_t record) const {
        return count_[static_cast<std::size_t>(record)] *
               (home(record) == ExpertHome::Host ? weight_ : 1);
    }

    void put(std::int32_t record, std::int32_t slot) {
        std::int32_t& owner = owner_[static_cast<std::size_t>(slot)];
        if (owner >= 0) { slot_[static_cast<std::size_t>(owner)] = -1; }
        owner                                       = record;
        slot_[static_cast<std::size_t>(record)]     = slot;
        referenced_[static_cast<std::size_t>(slot)] = 1;
    }

    void admit(std::int32_t record) {
        for (std::int32_t step = 0; step < (kReferenceLimit + 1) * capacity_; ++step) {
            const std::int32_t slot  = hand_;
            const std::int32_t owner = owner_[static_cast<std::size_t>(slot)];
            hand_                    = (hand_ + 1) % capacity_;
            if (owner >= 0 && used_.contains(owner)) { continue; }
            std::int32_t& referenced = referenced_[static_cast<std::size_t>(slot)];
            if (owner >= 0 && referenced > 0) {
                --referenced;
                continue;
            }
            const bool mirror = owner >= 0 && home(owner) != ExpertHome::Host;
            if (mirror ? value(record) <= value(owner) + 1
                       : owner >= 0 && filter_ && value(record) <= value(owner)) {
                return;
            }
            put(record, slot);
            return;
        }
    }

    Copies refill_one() {
        std::int32_t best = -1;
        for (std::int32_t r = 0; r < kRecords; ++r) {
            if (slot_[static_cast<std::size_t>(r)] >= 0 || !copyable(r)) { continue; }
            const bool tail = home(r) == ExpertHome::Host;
            if (!tail && count_[static_cast<std::size_t>(r)] < kMirrorAdmitCount) { continue; }
            if (best < 0 || value(r) > value(best) ||
                (value(r) == value(best) && tail && home(best) != ExpertHome::Host)) {
                best = r;
            }
        }
        if (best < 0) { return {}; }
        std::int32_t victim = -1;
        // Of equal victims the first one KV would take.
        for (std::int32_t s = capacity_; s-- > 0;) {
            const std::int32_t owner = owner_[static_cast<std::size_t>(s)];
            if (owner < 0) {
                victim = s;
                break;
            }
            if (victim < 0 || value(owner) < value(owner_[static_cast<std::size_t>(victim)])) {
                victim = s;
            }
        }
        const std::int32_t owner = owner_[static_cast<std::size_t>(victim)];
        if (owner >= 0 && value(best) <= value(owner) + 1) { return {}; }
        put(best, victim);
        return home(best) == ExpertHome::Host ? Copies{.tail = 1} : Copies{.mirror = 1};
    }

    void warm() {
        std::vector<std::int32_t> rank;
        for (std::int32_t r = 0; r < kRecords; ++r) {
            if (copyable(r)) { rank.push_back(r); }
        }
        const auto worth = [&](std::int32_t r) {
            return setup_.rates[static_cast<std::size_t>(r)] *
                   (home(r) == ExpertHome::Host ? weight_ : 1);
        };
        std::ranges::stable_sort(
            rank, [&](std::int32_t a, std::int32_t b) { return worth(a) > worth(b); });
        for (std::int32_t s = 0; s < capacity_ && static_cast<std::size_t>(s) < rank.size(); ++s) {
            put(rank[static_cast<std::size_t>(s)], s);
            referenced_[static_cast<std::size_t>(s)] = 0;
        }
    }

    std::vector<std::int32_t> slot_, owner_, referenced_, reads_;
    std::vector<std::int64_t> count_;
    std::set<std::int32_t> used_;
    std::int64_t lookups_  = 0;
    std::int32_t capacity_ = 0, hand_ = 0;
    std::int64_t weight_;
    bool filter_;
    bool missed_ = false;
};

// Keeps what is used again soonest per microsecond saved, or with `tail_only` the tail records used
// again soonest.
class Foresight : public Arm {
public:
    Foresight(const Setup& setup, const std::vector<Uses>& uses, bool tail_only)
        : Arm(setup), next_(kRecords, -1), tail_only_(tail_only) {
        // Before the first round everything may be resident; the first eviction keeps the best.
        for (std::size_t i = uses.size(); i-- > 0;) {
            for (const std::int32_t record : uses[i].record) {
                if (!keeps(record)) { continue; }
                if (resident(record)) { remove(record); }
                insert(record, static_cast<std::int32_t>(i));
            }
        }
    }

    [[nodiscard]] bool resident(std::int32_t record) const override {
        return next_[static_cast<std::size_t>(record)] >= 0;
    }

    void read_tail(std::int32_t /*record*/) override {}

    Copies settle(const Round& round, const Uses& uses,
                  std::span<const float> /*waits_us*/) override {
        band_ = expert_band(round.columns);
        for (std::size_t i = 0; i < uses.record.size(); ++i) {
            const std::int32_t record = uses.record[i];
            if (!keeps(record)) { continue; }
            if (resident(record)) { remove(record); }
            if (uses.next[i] != kNever) { insert(record, uses.next[i]); }
        }
        ++now_;
        shrink();
        return {};
    }

    void set_free_extents(std::int32_t extents) override {
        capacity_ = static_cast<std::size_t>(capacity(extents));
        shrink();
    }

private:
    [[nodiscard]] bool keeps(std::int32_t record) const {
        return tail_only_ ? home(record) == ExpertHome::Host : copyable(record);
    }

    [[nodiscard]] std::size_t class_of(std::int32_t record) const {
        return home(record) == ExpertHome::Host ? 0 : 1;
    }

    void insert(std::int32_t record, std::int32_t next) {
        next_[static_cast<std::size_t>(record)] = next;
        by_next_[class_of(record)].insert({next, record});
    }

    void remove(std::int32_t record) {
        std::int32_t& next = next_[static_cast<std::size_t>(record)];
        by_next_[class_of(record)].erase({next, record});
        next = -1;
    }

    void shrink() {
        while (by_next_[0].size() + by_next_[1].size() > capacity_) {
            double least        = std::numeric_limits<double>::infinity();
            std::int32_t victim = -1;
            for (std::size_t c = 0; c < 2; ++c) {
                if (by_next_[c].empty()) { continue; }
                const auto& [next, record] = *by_next_[c].rbegin();
                const double value =
                    setup_.options.savings.us[static_cast<std::size_t>(home(record))][band_] /
                    (next - now_ + 1);
                if (value < least) {
                    least  = value;
                    victim = record;
                }
            }
            remove(victim);
        }
    }

    std::vector<std::int32_t> next_; // the next use of a resident record, else -1
    std::array<std::set<std::pair<std::int32_t, std::int32_t>>, 2> by_next_;
    std::size_t capacity_ = 0;
    std::size_t band_     = expert_band(setup_.options.cache.start_columns);
    std::int32_t now_     = 0;
    bool tail_only_;
};

std::vector<double> numbers(const std::string& list) {
    std::vector<double> values;
    std::size_t at = 0;
    while (at <= list.size()) {
        const std::size_t comma = std::min(list.find(',', at), list.size());
        const std::string part  = list.substr(at, comma - at);
        char* end               = nullptr;
        values.push_back(std::strtod(part.c_str(), &end));
        if (part.empty() || *end != '\0') { throw std::runtime_error("not a number: " + part); }
        at = comma + 1;
    }
    return values;
}

std::unique_ptr<Arm> make_arm(std::string_view name, const Setup& setup,
                              const std::vector<Uses>& uses) {
    const Options& o = setup.options;
    if (name == "none") { return std::make_unique<NoCache>(setup); }
    if (name == "static") { return std::make_unique<StaticCache>(setup); }
    if (name == "recency") { return std::make_unique<RecencyCache>(setup); }
    constexpr std::string_view kRatio = "ratio-", kEmpty = "+empty";
    const bool only_empty       = name.ends_with(kEmpty);
    const std::string_view base = name.substr(0, name.size() - (only_empty ? kEmpty.size() : 0));
    if (base == "layers") {
        ExpertCacheConfig config = o.cache;
        config.balance_layers    = true;
        config.bank_mirrors      = true;
        return std::make_unique<PolicyCache>(setup, config, o.savings);
    }
    if (base == "value" || base.starts_with(kRatio)) {
        ExpertCacheConfig config   = o.cache;
        config.tail_fills_displace = !only_empty;
        if (base != "value") {
            config.repeat_ratio = numbers(std::string(base.substr(kRatio.size()))).at(0);
        }
        return std::make_unique<PolicyCache>(setup, config, o.savings);
    }
    if (name == "flash-rule") { return std::make_unique<FlashRule>(setup); }
    if (name == "foresight" || name == "tail-bound") {
        return std::make_unique<Foresight>(setup, uses, name == "tail-bound");
    }
    ExpertSavings savings = o.savings;
    auto& tail            = savings.us[static_cast<std::size_t>(ExpertHome::Host)];
    auto& mirror          = savings.us[static_cast<std::size_t>(ExpertHome::Helper0)];
    if (name == "counts") {
        ExpertCacheConfig config = o.cache;
        config.fill_cost_us      = 0.0;
        tail.fill(1.0);
        mirror.fill(1.0);
        return std::make_unique<PolicyCache>(setup, config, savings);
    }
    if (name == "flash") {
        mirror.fill(4.0);
        tail.fill(4.0 * flex_tail_weight(setup.chats));
        return std::make_unique<PolicyCache>(setup, o.cache, savings);
    }
    throw std::runtime_error("unknown policy " + std::string(name));
}

// --- Replay -------------------------------------------------------------------------------------

constexpr std::array<std::string_view, 10> kArms{"value",     "layers",    "none",  "static",
                                                 "recency",   "counts",    "flash", "flash-rule",
                                                 "foresight", "tail-bound"};

struct Result {
    std::vector<double> unit_us;
    double tokens = 0.0, ram = 0.0, helper = 0.0, tail_copies = 0.0, mirror_copies = 0.0;
    double host_us = 0.0; // wall time of settle

    [[nodiscard]] double total_us() const {
        return std::accumulate(unit_us.begin(), unit_us.end(), 0.0);
    }

    void add(const Result& other) {
        unit_us.resize(other.unit_us.size());
        std::ranges::transform(unit_us, other.unit_us, unit_us.begin(), std::plus<>());
        tokens += other.tokens;
        ram += other.ram;
        helper += other.helper;
        tail_copies += other.tail_copies;
        mirror_copies += other.mirror_copies;
        host_us += other.host_us;
    }
};

Result replay(Arm& arm, const Setup& setup, const Case& traffic, std::int32_t units,
              const std::vector<Uses>& uses, std::int32_t free_extents) {
    const std::vector<Round>& rounds = traffic.rounds;
    LayerModel model;
    if (setup.options.slow_exchange) {
        model.exchange_first  = 37.0;
        model.exchange_column = 2.5;
    }
    Result result;
    result.unit_us.assign(static_cast<std::size_t>(units), 0.0);
    std::int32_t present = setup.options.jump ? kExtents : free_extents;
    arm.set_free_extents(present);
    double since_jump_us = 0.0;
    for (std::size_t i = 0; i < rounds.size(); ++i) {
        if (setup.options.jump && 2 * i >= rounds.size() && present > free_extents) {
            // From an empty pool to the case's fill within a minute.
            const auto target =
                std::max(free_extents,
                         kExtents - static_cast<std::int32_t>(since_jump_us / 60e6 * kExtents));
            if (target < present) { arm.set_free_extents(present = target); }
        }
        const Round& round = rounds[i];
        double time        = LayerModel::outside(round);
        std::array<float, kLayers> waits{};
        for (std::size_t l = 0; l < kLayers; ++l) {
            std::int32_t local = 0, ram = 0, helper = 0;
            const std::size_t per_layer = round.ids.size() / kLayers;
            arm.begin_layer(static_cast<std::int32_t>(l),
                            std::span(round.ids).subspan(l * per_layer, per_layer));
            for (std::size_t k = uses[i].first[l]; k < uses[i].first[l + 1]; ++k) {
                const std::int32_t record = uses[i].record[k];
                const ExpertHome home     = setup.placement.home[static_cast<std::size_t>(record)];
                if (home == ExpertHome::Primary || arm.resident(record)) {
                    ++local;
                } else if (home == ExpertHome::Host) {
                    ++ram;
                    arm.read_tail(record);
                } else {
                    ++helper;
                }
            }
            time += model.layer(round.columns, local, ram, helper);
            waits.at(l) = static_cast<float>(std::max(
                0.0, model.helper_part(round.columns, helper) - LayerModel::primary(local + ram)));
            result.ram += ram;
            result.helper += helper;
            arm.end_layer(std::span(uses[i].record)
                              .subspan(uses[i].first[l], uses[i].first[l + 1] - uses[i].first[l]));
        }
        const auto start    = std::chrono::steady_clock::now();
        const Copies copies = arm.settle(round, uses[i], waits);
        result.host_us +=
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                .count();
        time += setup.options.cache.fill_cost_us * static_cast<double>(copies.tail + copies.mirror);
        result.tail_copies += static_cast<double>(copies.tail);
        result.mirror_copies += static_cast<double>(copies.mirror);
        result.tokens += LayerModel::tokens(round);
        result.unit_us[static_cast<std::size_t>(traffic.unit[i])] += time;
        if (2 * i >= rounds.size()) { since_jump_us += time; }
    }
    return result;
}

// Fewer independent units than this give no usable interval.
constexpr std::size_t kLeastUnits = 5;

// The 95% interval of how much longer `other` takes than `base`, in percent, over resampled units.
std::string slower_interval(const Result& base, const Result& other) {
    const std::size_t units = base.unit_us.size();
    if (units < kLeastUnits) { return "[too few units]"; }
    std::mt19937_64 random(1);
    std::vector<double> samples;
    for (std::int32_t s = 0; s < 2000; ++s) {
        double b = 0.0, o = 0.0;
        for (std::size_t k = 0; k < units; ++k) {
            const std::size_t unit = random() % units;
            b += base.unit_us[unit];
            o += other.unit_us[unit];
        }
        samples.push_back(100.0 * (o / b - 1.0));
    }
    std::ranges::sort(samples);
    std::array<char, 40> text{};
    std::snprintf(text.data(), text.size(), "[%6.2f, %6.2f]", samples[50], samples[1949]);
    return text.data();
}

std::int32_t median_chats(const std::vector<Round>& rounds) {
    std::vector<std::int32_t> chats;
    for (const Round& round : rounds) { chats.push_back(round.chats); }
    const auto middle = chats.begin() + static_cast<std::ptrdiff_t>(chats.size() / 2);
    std::ranges::nth_element(chats, middle);
    return *middle;
}

// Every case starts with a cache filled by the starting counts, as after a restart, so cases stay
// independent of each other.
void run_replay(const std::vector<std::string>& traces, const Options& options,
                const std::vector<std::string>& arms) {
    std::vector<Case> cases;
    for (const std::string& path : traces) {
        Case one{.name = path, .rounds = read_trace(path), .unit = {}, .units = {{path}}};
        one.unit.assign(one.rounds.size(), 0);
        cases.push_back(std::move(one));
    }
    if (!options.selection.groups.empty()) {
        for (const nlohmann::json& group : read_groups(options.selection)) {
            cases.push_back(read_group(group));
        }
    }
    if (options.combine > 1) { cases = {combine(cases, options.combine)}; }
    std::erase_if(cases, [](const Case& one) { return one.rounds.empty(); });
    if (cases.empty()) { throw std::runtime_error("no complete round to replay"); }

    Setup setup{.placement = {}, .rates = column_rates(options), .options = options};
    setup.placement = place(setup.rates, options);
    const auto cell = [&](std::size_t extents, std::size_t arm) {
        return extents * arms.size() + arm;
    };
    std::vector<Result> results(options.free_extents.size() * arms.size());
    double rounds = 0.0, columns = 0.0, lookups = 0.0, primary = 0.0, tail = 0.0;
    const std::int32_t units = join_units(cases);
    for (const Case& one : cases) {
        const std::vector<Uses> uses = distinct_uses(one.rounds);
        setup.chats                  = median_chats(one.rounds);
        rounds += static_cast<double>(one.rounds.size());
        for (const Round& round : one.rounds) { columns += round.columns; }
        for (const Uses& use : uses) {
            for (const std::int32_t record : use.record) {
                const ExpertHome home = setup.placement.home[static_cast<std::size_t>(record)];
                ++lookups;
                primary += home == ExpertHome::Primary ? 1.0 : 0.0;
                tail += home == ExpertHome::Host ? 1.0 : 0.0;
            }
        }
        for (std::size_t x = 0; x < options.free_extents.size(); ++x) {
            for (std::size_t a = 0; a < arms.size(); ++a) {
                const auto arm = make_arm(arms[a], setup, uses);
                results[cell(x, a)].add(
                    replay(*arm, setup, one, units, uses, options.free_extents[x]));
            }
        }
    }
    std::printf("cases %zu, independent units %d, rounds %.0f, columns per round %.2f, distinct "
                "experts per round %.1f, of these at home on the primary %.1f%%, in the tail "
                "%.2f%%\n",
                cases.size(), units, rounds, columns / rounds, lookups / rounds,
                100.0 * primary / lookups, 100.0 * tail / lookups);
    std::printf("%-7s %-6s %-15s %9s %9s %9s %9s %9s %8s %25s %9s\n", "extents", "slots", "policy",
                "RAM/rnd", "tail+/rnd", "mirr+/rnd", "help/rnd", "ms/rnd", "tok/s",
                "slower than first %", "settle us");
    for (std::size_t x = 0; x < options.free_extents.size(); ++x) {
        const std::int32_t extents = options.free_extents[x];
        const Result& base         = results[cell(x, 0)];
        for (std::size_t a = 0; a < arms.size(); ++a) {
            const Result& result = results[cell(x, a)];
            std::printf("%-7d %-6d %-15s %9.2f ", extents,
                        options.cache.fixed_slots + extents * kSlotsPerExtent, arms[a].c_str(),
                        result.ram / rounds);
            if (arms[a] == "tail-bound") {
                std::printf("%9s least tail records from host RAM\n", "");
                continue;
            }
            std::printf("%9.2f %9.2f %9.1f %9.3f %8.0f %7.2f %17s %9.1f\n",
                        result.tail_copies / rounds, result.mirror_copies / rounds,
                        result.helper / rounds, result.total_us() / rounds / 1000.0,
                        result.tokens / result.total_us() * 1e6,
                        100.0 * (result.total_us() / base.total_us() - 1.0),
                        slower_interval(base, result).c_str(), result.host_us / rounds);
        }
    }
}

int run(std::vector<std::string> args) {
    constexpr const char* kUsage =
        "usage: ninfer_mistral5_expert_cache_replay synthesize OUT [--tokens N] [--off SHARE] "
        "[--seed S] [--repeat SHARE] [--load L]\n"
        "       ninfer_mistral5_expert_cache_replay replay TRACE...|--groups traces.jsonl\n"
        "         [--half fit|held-out] [--kind KIND] [--at-once CHATS] [--combine CHATS]\n"
        "         [--extents A,B,...] [--jump] [--arms A,B,...] [--counts compiled|fit|TRACE]\n"
        "         [--half-life COLUMNS] [--recent ROUNDS] [--fixed SLOTS] [--ready SLOTS] "
        "[--fill-cost US]\n"
        "         [--fills AFTER_READS,AFTER_QUIET] [--deadband USES] [--arrival-charge USES]\n"
        "         [--tail-us B1,...,B6] [--mirror-us B1,...,B6] [--host-copies RECORDS]\n"
        "         [--slow-exchange] [--bank-mirrors]\n"
        "A TRACE holds one request. The groups of --groups are of the half held-out unless --half "
        "says\nfit. The first policy of --arms is the one the others are compared with. --jump "
        "starts with\nan empty pool and fills it to the case's free extents within a minute from "
        "the middle on. --bank-mirrors lets helper records without a host copy have mirrors, "
        "as\nthe server's --expert-mirrors any does; for the policies of the product's class.\n";
    if (args.empty() || args[0] == "--help") {
        std::fputs(kUsage, args.empty() ? stderr : stdout);
        return args.empty() ? 2 : 0;
    }
    const std::string command = args[0];
    std::vector<std::string> paths;
    std::vector<std::string> arms(kArms.begin(), kArms.end());
    Options options;
    std::int64_t tokens = 20000;
    double off          = 0.35;
    double repeat       = 0.3;
    std::uint64_t seed  = 1;
    std::uint64_t load  = 0;
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string& name = args[i];
        if (!name.starts_with("--")) {
            paths.push_back(name);
            continue;
        }
        if (name == "--jump" || name == "--slow-exchange" || name == "--bank-mirrors") {
            (name == "--jump"            ? options.jump
             : name == "--slow-exchange" ? options.slow_exchange
                                         : options.cache.bank_mirrors) = true;
            continue;
        }
        if (i + 1 == args.size()) { throw std::runtime_error(name + " needs a value"); }
        const std::string value = args[++i];
        if (name == "--counts" || name == "--groups" || name == "--half" || name == "--kind") {
            (name == "--counts"   ? options.counts
             : name == "--groups" ? options.selection.groups
             : name == "--half"   ? options.selection.half
                                  : options.selection.kind) = value;
            continue;
        }
        if (name == "--arms") {
            arms.clear();
            for (std::size_t at = 0; at <= value.size();) {
                const std::size_t comma = std::min(value.find(',', at), value.size());
                arms.push_back(value.substr(at, comma - at));
                at = comma + 1;
            }
            continue;
        }
        const std::vector<double> list = numbers(value);
        const auto whole               = static_cast<std::int32_t>(list[0]);
        const auto row                 = [&](ExpertHome home) {
            if (list.size() != kExpertBands) { throw std::runtime_error(name + " needs 6 values"); }
            std::ranges::copy(list, options.savings.us[static_cast<std::size_t>(home)].begin());
        };
        if (name == "--tokens") {
            tokens = static_cast<std::int64_t>(list[0]);
        } else if (name == "--off") {
            off = list[0];
        } else if (name == "--repeat") {
            repeat = list[0];
        } else if (name == "--seed") {
            seed = static_cast<std::uint64_t>(list[0]);
        } else if (name == "--load") {
            load = static_cast<std::uint64_t>(list[0]);
        } else if (name == "--combine") {
            options.combine = whole;
        } else if (name == "--at-once") {
            options.selection.chats = whole;
        } else if (name == "--extents") {
            options.free_extents.assign(list.begin(), list.end());
        } else if (name == "--half-life") {
            options.cache.half_life_columns = list[0];
        } else if (name == "--recent") {
            options.cache.recent_half_life_rounds = list[0];
        } else if (name == "--fixed") {
            options.cache.fixed_slots = whole;
        } else if (name == "--ready") {
            options.cache.ready_slots = whole;
        } else if (name == "--fill-cost") {
            options.cache.fill_cost_us = list[0];
        } else if (name == "--deadband") {
            options.cache.deadband_uses = list[0];
        } else if (name == "--arrival-charge") {
            options.cache.arrival_charge_uses = list[0];
        } else if (name == "--host-copies") {
            options.host_copies = whole;
        } else if (name == "--fills" && list.size() == 2) {
            options.cache.fills_after_reads = whole;
            options.cache.fills_after_quiet = static_cast<std::int32_t>(list[1]);
        } else if (name == "--tail-us") {
            row(ExpertHome::Host);
        } else if (name == "--mirror-us") {
            row(ExpertHome::Helper0);
        } else {
            throw std::runtime_error("unknown or malformed option " + name);
        }
    }
    if (std::ranges::any_of(options.free_extents,
                            [](std::int32_t x) { return x < 0 || x > kExtents; }) ||
        options.combine < 1) {
        throw std::runtime_error("--extents are 0 to 96 and --combine is at least 1");
    }
    const bool grouped = !options.selection.groups.empty();
    if (options.selection.half != "fit" && options.selection.half != "held-out") {
        throw std::runtime_error("--half is fit or held-out");
    }
    if (options.counts == "fit" && (!grouped || options.selection.half == "fit")) {
        throw std::runtime_error("--counts fit needs --groups and another half than fit");
    }
    if (options.counts != "compiled" && options.counts != "fit") {
        // The groups' traces are in one file, which a --counts file cannot separate by half.
        if (grouped) { throw std::runtime_error("with --groups, --counts is compiled or fit"); }
        if (std::ranges::any_of(paths, [&](const std::string& path) {
                return std::filesystem::equivalent(path, options.counts);
            })) {
            throw std::runtime_error("--counts names a trace that is replayed");
        }
    }
    // The fixed part comes out of the primary's homes, and a small one has no staging slots.
    options.primary_homes += 256 - options.cache.fixed_slots;
    options.cache.staging_slots =
        std::min(options.cache.staging_slots,
                 std::max(0, options.cache.fixed_slots - options.cache.ready_slots));
    if (command == "synthesize" && paths.size() == 1) {
        synthesize(paths[0], tokens, off, repeat, seed, load);
    } else if (command == "replay" && paths.empty() == grouped) {
        std::set<std::int32_t> at_once{options.selection.chats};
        if (grouped && options.selection.chats == 0 && options.combine == 1) {
            at_once.clear();
            for (const nlohmann::json& group : read_groups(options.selection)) {
                at_once.insert(group.at("chats").get<std::int32_t>());
            }
        }
        for (const std::int32_t chats : at_once) {
            if (at_once.size() > 1) { std::printf("groups of %d chats at once\n", chats); }
            options.selection.chats = chats;
            run_replay(paths, options, arms);
        }
    } else {
        std::fputs(kUsage, stderr);
        return 2;
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return run({argv + 1, argv + argc});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
