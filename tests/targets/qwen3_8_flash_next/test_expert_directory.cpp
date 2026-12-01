// The residency directory (runtime/expert_offload/expert_directory.h) against an independent
// placement model: random two-layer placements over P, H and RAM with slack RAM slots run many
// random exchanges (P <-> RAM, H <-> RAM and the staged P <-> H) as the executor drives them, one
// primitive step at a time in a random interleaving of up to four exchanges in flight. After every
// step the test checks the directory's validate(), each record's slot against the model, the busy
// marks, the derived bitsets and table entries against values computed from the model alone, and
// every commit's MoE entry (moe_commit_entry) pre- and post-state words. It also checks that a
// commit with a stale pre-state, a second reservation of a busy slot and a release of an idle slot
// are refused, and that construction rejects a record with no slot or with two.

#include "runtime/expert_offload_names.h"
#include "runtime/expert_offload/expert_directory.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::targets::qwen3_8_flash_next;
using ops::MoeExpertCodec;

constexpr std::int32_t kLayers  = 2;
constexpr std::int32_t kRecords = kLayers * ops::kMoeExperts;
constexpr std::int32_t kSlack   = 4;

void check(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

template <typename F>
void expect_throw(F&& f, const std::string& message) {
    try {
        std::invoke(std::forward<F>(f));
    } catch (const std::logic_error&) { return; } // std::invalid_argument included
    throw std::runtime_error("not refused: " + message);
}

constexpr std::size_t at(ExpertLocation location) { return static_cast<std::size_t>(location); }

// Distinct fake addresses per location: base + (codec * 4096 + index) * 256.
std::uint64_t address_of(ExpertLocation location, std::size_t codec, std::size_t index) {
    return (std::uint64_t{0x10} + at(location)) << 40 | ((codec * 4096 + index) * 256);
}

struct Setup {
    std::vector<ExpertRecordClass> classes;
    std::vector<std::byte> host_bytes;
    ExpertDirectory::Pools pools;
};

Setup random_setup(std::mt19937& rng) {
    Setup setup;
    setup.classes.resize(kRecords);
    for (auto& location : setup.pools) { location.resize(kMoeExpertClasses); }
    std::uniform_int_distribution<int> roll(0, 9);
    std::array<std::array<std::vector<std::int32_t>, 2>, 3> members;
    for (std::int32_t code = 0; code < kRecords; ++code) {
        const auto codec = roll(rng) == 0 ? MoeExpertCodec::Nvfp4G16 : MoeExpertCodec::F3G32;
        setup.classes[static_cast<std::size_t>(code)] = moe_record_class(codec);
        const int where                               = roll(rng);
        const ExpertLocation location                 = where < 3   ? ExpertLocation::Primary
                                                        : where < 8 ? ExpertLocation::Helper
                                                                    : ExpertLocation::Ram;
        members[at(location)][static_cast<std::size_t>(codec)].push_back(code);
    }
    // One host byte per RAM slot stands in for its host address.
    setup.host_bytes.resize(2 * (kRecords + kSlack));
    std::size_t host_next = 0;
    for (std::size_t location = 0; location < 3; ++location) {
        for (std::size_t codec = 0; codec < 2; ++codec) {
            const auto loc                         = static_cast<ExpertLocation>(location);
            auto& pool                             = setup.pools[location][codec];
            const std::vector<std::int32_t>& codes = members[location][codec];
            const std::size_t slots = codes.size() + (loc == ExpertLocation::Ram ? kSlack : 0);
            pool.resize(slots);
            for (std::size_t index = 0; index < slots; ++index) {
                pool[index].address = address_of(loc, codec, index);
                pool[index].record  = index < codes.size() ? codes[index] : -1;
                if (loc == ExpertLocation::Ram) {
                    pool[index].host = &setup.host_bytes[host_next++];
                }
            }
        }
    }
    return setup;
}

// The model: each record's location and slot index, and the busy sets.
struct Model {
    std::vector<ExpertSlotId> slot;
    std::vector<bool> busy_record;
    std::vector<ExpertSlotId> busy_slots;
};

std::uint64_t model_expert(const Model& model, std::int32_t code) {
    const ExpertSlotId id   = model.slot[static_cast<std::size_t>(code)];
    const std::uint64_t tag = index_of(id.record_class);
    return id.location == ExpertLocation::Helper
               ? tag
               : address_of(id.location, index_of(id.record_class),
                            static_cast<std::size_t>(id.index)) |
                     tag;
}

void check_against_model(const ExpertDirectory& directory, const Model& model,
                         const std::string& label) {
    directory.validate();
    std::vector<std::uint32_t> local(kRecords / 32), eligible(kRecords / 32), mirror(kRecords / 32);
    moe_write_bitsets(directory, local, eligible, mirror);
    for (std::int32_t code = 0; code < kRecords; ++code) {
        const auto c          = static_cast<std::size_t>(code);
        const ExpertSlotId id = model.slot[c];
        check(directory.slot_of(code) == id, label + ": slot of record " + std::to_string(code));
        check(directory.busy(code) == model.busy_record[c], label + ": busy record");
        const bool f3  = moe_codec(id.record_class) == MoeExpertCodec::F3G32;
        const auto bit = [&](const std::vector<std::uint32_t>& bits) {
            return ((bits[c / 32] >> (c % 32)) & 1U) != 0;
        };
        check(bit(local) == (id.location != ExpertLocation::Helper), label + ": local bit");
        check(bit(eligible) == (f3 && id.location == ExpertLocation::Ram), label + ": eligible");
        check(bit(mirror) == (f3 && id.location == ExpertLocation::Helper), label + ": mirror");
        const std::uint64_t expert = model_expert(model, code);
        check(moe_durable_expert_entry(directory, code) == expert, label + ": expert entry");
        check(moe_durable_host_entry(directory, code) ==
                  (id.location == ExpertLocation::Ram ? expert : index_of(id.record_class)),
              label + ": host entry");
    }
    for (std::size_t location = 0; location < 3; ++location) {
        for (std::size_t codec = 0; codec < 2; ++codec) {
            const auto pool = directory.pool(static_cast<ExpertLocation>(location),
                                             static_cast<ExpertRecordClass>(codec));
            for (std::size_t index = 0; index < pool.size(); ++index) {
                const ExpertSlotId id{static_cast<ExpertLocation>(location),
                                      static_cast<ExpertRecordClass>(codec),
                                      static_cast<std::int32_t>(index)};
                check(pool[index].busy ==
                          (std::ranges::find(model.busy_slots, id) != model.busy_slots.end()),
                      label + ": busy slot");
            }
        }
    }
}

struct Exchange {
    std::vector<ExpertSlotId> slots; // filled as the steps run
    std::vector<std::function<void(ExpertDirectory&, Model&, Exchange&)>> steps;
    std::size_t next = 0;
    std::vector<std::int32_t> records;
};

void mark_busy(Model& model, ExpertSlotId id) { model.busy_slots.push_back(id); }

void unmark_busy(Model& model, ExpertSlotId id) {
    model.busy_slots.erase(std::ranges::find(model.busy_slots, id));
}

// A move step: commit `record` from its current slot to the exchange's slot `target`, then check
// the entry against the model before updating it.
void commit_step(ExpertDirectory& directory, Model& model, std::int32_t record, ExpertSlotId to) {
    const auto c               = static_cast<std::size_t>(record);
    const ExpertSlotId from    = model.slot[c];
    const std::uint64_t before = model_expert(model, record);
    const std::uint64_t host_before =
        from.location == ExpertLocation::Ram ? before : index_of(from.record_class);
    const ExpertCommitEntry entry = moe_commit_entry(directory.commit(record, from, to));
    model.slot[c]                 = to;
    if (std::ranges::find(model.busy_slots, from) == model.busy_slots.end()) {
        mark_busy(model, from);
    }
    const std::uint64_t after = model_expert(model, record);
    const auto word           = [&entry](ops::MoeResidencyEntryWord w) {
        return static_cast<std::uint64_t>(entry[static_cast<std::size_t>(w)]);
    };
    check(word(ops::MoeResidencyEntryWord::Code) == static_cast<std::uint64_t>(record), "code");
    check(word(ops::MoeResidencyEntryWord::ExpectedExpert) == before, "expected expert");
    check(word(ops::MoeResidencyEntryWord::ExpectedHost) == host_before, "expected host");
    check(word(ops::MoeResidencyEntryWord::Expert) == after, "new expert");
    const bool f3 = moe_codec(to.record_class) == MoeExpertCodec::F3G32;
    check(word(ops::MoeResidencyEntryWord::Host) ==
              (to.location == ExpertLocation::Ram ? after : index_of(to.record_class)),
          "new host");
    const std::uint64_t bits =
        (to.location != ExpertLocation::Helper ? ops::kMoeResidencyLocal : 0) |
        (f3 && to.location == ExpertLocation::Ram ? ops::kMoeResidencyEligible : 0) |
        (f3 && to.location == ExpertLocation::Helper ? ops::kMoeResidencyMirror : 0);
    check(word(ops::MoeResidencyEntryWord::Bits) == bits, "bits");
}

// Builds an exchange of `up` (moving to `down`'s location) and `down` as the executor runs it.
// P <-> H stages `up` in a slack RAM slot without committing it there.
Exchange make_exchange(std::int32_t up, std::int32_t down, const Model& model) {
    Exchange exchange;
    exchange.records              = {up, down};
    const ExpertSlotId up_slot    = model.slot[static_cast<std::size_t>(up)];
    const ExpertSlotId down_slot  = model.slot[static_cast<std::size_t>(down)];
    const ExpertRecordClass codec = up_slot.record_class;
    const bool staged =
        up_slot.location == ExpertLocation::Helper && down_slot.location == ExpertLocation::Primary;
    // The start takes every slot the exchange needs at once: down's slot (slots[0], up's
    // destination), a slack RAM slot for down (slots[1]) and, staged, one for up (slots[2]).
    const auto begin = [up, down, down_slot, codec, staged](ExpertDirectory& directory, Model& m,
                                                            Exchange& x) {
        directory.set_busy(up, true);
        directory.set_busy(down, true);
        m.busy_record[static_cast<std::size_t>(up)]   = true;
        m.busy_record[static_cast<std::size_t>(down)] = true;
        directory.reserve_occupied(down_slot, down);
        mark_busy(m, down_slot);
        x.slots.push_back(down_slot);
        for (int slack = 0; slack < (staged ? 2 : 1); ++slack) {
            const ExpertSlotId id = directory.reserve(ExpertLocation::Ram, codec);
            check(id.index >= 0, "slack must be free when the exchange starts");
            mark_busy(m, id);
            x.slots.push_back(id);
        }
    };
    const auto finish = [up, down](ExpertDirectory& directory, Model& m, Exchange&) {
        directory.set_busy(up, false);
        directory.set_busy(down, false);
        m.busy_record[static_cast<std::size_t>(up)]   = false;
        m.busy_record[static_cast<std::size_t>(down)] = false;
    };
    const auto release = [](int index) {
        return [index](ExpertDirectory& directory, Model& m, Exchange& x) {
            const ExpertSlotId id = x.slots[static_cast<std::size_t>(index)];
            directory.release(id);
            unmark_busy(m, id);
        };
    };
    exchange.steps.push_back(begin);
    if (staged) {
        exchange.steps.push_back([down](ExpertDirectory& d, Model& m, Exchange& x) {
            commit_step(d, m, down, x.slots[1]);
        });
        // r commits from H straight into the freed P slot; the staging slot only carried bytes.
        exchange.steps.push_back([up](ExpertDirectory& d, Model& m, Exchange& x) {
            x.slots.push_back(m.slot[static_cast<std::size_t>(up)]); // slots[3]: up's bank slot
            commit_step(d, m, up, x.slots[0]);
        });
        exchange.steps.push_back(release(2));
        exchange.steps.push_back([down](ExpertDirectory& d, Model& m, Exchange& x) {
            commit_step(d, m, down, x.slots[3]);
        });
        exchange.steps.push_back(release(0));
        exchange.steps.push_back(release(1));
        exchange.steps.push_back(release(3));
    } else {
        // down -> RAM slack, then up -> down's freed slot; up's RAM slot frees after its fence.
        exchange.steps.push_back([down](ExpertDirectory& d, Model& m, Exchange& x) {
            commit_step(d, m, down, x.slots[1]);
        });
        exchange.steps.push_back([up](ExpertDirectory& d, Model& m, Exchange& x) {
            x.slots.push_back(m.slot[static_cast<std::size_t>(up)]); // slots[2]: up's RAM slot
            commit_step(d, m, up, x.slots[0]);
        });
        exchange.steps.push_back(release(0));
        exchange.steps.push_back(release(1));
        exchange.steps.push_back(release(2));
    }
    exchange.steps.push_back(finish);
    return exchange;
}

int run(std::uint32_t seed) {
    std::mt19937 rng(seed);
    Setup setup = random_setup(rng);
    ExpertDirectory directory(setup.classes, kMoeClassBytes, setup.pools);
    Model model{.slot        = std::vector<ExpertSlotId>(kRecords),
                .busy_record = std::vector<bool>(kRecords, false),
                .busy_slots  = {}};
    for (std::int32_t code = 0; code < kRecords; ++code) {
        model.slot[static_cast<std::size_t>(code)] = directory.slot_of(code);
    }
    check_against_model(directory, model, "initial");
    std::vector<Exchange> running;
    int exchanges = 0;
    for (int step = 0; step < 6000; ++step) {
        if (running.size() < 4 && std::uniform_int_distribution<int>(0, 2)(rng) == 0) {
            // Pick an idle pair of one codec at different locations where up comes from RAM, or
            // from H into P; slack must cover the exchange.
            const auto up   = std::uniform_int_distribution<std::int32_t>(0, kRecords - 1)(rng);
            const auto down = std::uniform_int_distribution<std::int32_t>(0, kRecords - 1)(rng);
            const ExpertSlotId u = model.slot[static_cast<std::size_t>(up)];
            const ExpertSlotId d = model.slot[static_cast<std::size_t>(down)];
            const bool kind_ok =
                (u.location == ExpertLocation::Ram && d.location != ExpertLocation::Ram) ||
                (u.location == ExpertLocation::Helper && d.location == ExpertLocation::Primary);
            const auto free_ram = std::ranges::count_if(
                directory.pool(ExpertLocation::Ram, u.record_class),
                [](const ExpertSlot& slot) { return slot.record < 0 && !slot.busy; });
            const int needs = u.location == ExpertLocation::Helper ? 2 : 1;
            if (up != down && u.record_class == d.record_class && kind_ok &&
                !model.busy_record[static_cast<std::size_t>(up)] &&
                !model.busy_record[static_cast<std::size_t>(down)] && free_ram >= needs) {
                // The start runs at once: it takes the slack the check above counted.
                Exchange& started = running.emplace_back(make_exchange(up, down, model));
                started.steps[started.next++](directory, model, started);
                ++exchanges;
            }
        }
        if (running.empty()) { continue; }
        auto& exchange =
            running[std::uniform_int_distribution<std::size_t>(0, running.size() - 1)(rng)];
        exchange.steps[exchange.next++](directory, model, exchange);
        check_against_model(directory, model,
                            "seed " + std::to_string(seed) + " step " + std::to_string(step));
        std::erase_if(running, [](const Exchange& x) { return x.next == x.steps.size(); });
    }
    check(exchanges > 100, "too few exchanges ran");
    return exchanges;
}

void check_refusals() {
    std::mt19937 rng(1);
    Setup setup = random_setup(rng);
    ExpertDirectory directory(setup.classes, kMoeClassBytes, setup.pools);
    std::int32_t ram_record = -1;
    for (std::int32_t code = 0; code < kRecords && ram_record < 0; ++code) {
        if (directory.location(code) == ExpertLocation::Ram) { ram_record = code; }
    }
    const ExpertSlotId ram        = directory.slot_of(ram_record);
    const ExpertRecordClass codec = ram.record_class;
    const ExpertSlotId slack      = directory.reserve(ExpertLocation::Ram, codec);
    check(slack.index >= 0, "slack reservation");
    expect_throw([&] { directory.reserve_occupied(slack, ram_record); }, "occupied reserve of a "
                                                                         "slot the record is not "
                                                                         "in");
    // A commit from a slot the record does not occupy is a stale pre-state.
    ExpertSlotId wrong = ram;
    wrong.index        = slack.index;
    expect_throw([&] { static_cast<void>(directory.commit(ram_record, wrong, slack)); },
                 "stale pre-state");
    expect_throw([&] { static_cast<void>(directory.commit(ram_record, ram, ram)); },
                 "commit into an occupied slot");
    directory.release(slack);
    expect_throw([&] { directory.release(slack); }, "release of an idle slot");
    Setup missing                                            = random_setup(rng);
    missing.pools[at(ExpertLocation::Ram)][1].front().record = -1;
    expect_throw([&] { ExpertDirectory(missing.classes, kMoeClassBytes, missing.pools); },
                 "record without slot");
    Setup twice = random_setup(rng);
    twice.pools[at(ExpertLocation::Ram)][1].back().record =
        twice.pools[at(ExpertLocation::Ram)][1].front().record;
    expect_throw([&] { ExpertDirectory(twice.classes, kMoeClassBytes, twice.pools); },
                 "record in two slots");
}

} // namespace

int main() {
    try {
        check_refusals();
        int exchanges = 0;
        for (std::uint32_t seed = 2; seed < 6; ++seed) { exchanges += run(seed); }
        std::cout << "expert directory: " << exchanges << " exchanges ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
