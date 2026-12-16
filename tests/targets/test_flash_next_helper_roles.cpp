// The two-helper role rule over fake sysfs trees. The chipset chain is copied from the
// development host (R9700 #1 behind two chipset switches on the Gen4 x4 uplink). The production
// layout bifurcates the 5090's CPU x16 slot into two Gen5 x8 root ports, the 5090 on one and
// R9700 #2 on the other. No device runtime is used.
#include "targets/startup_options.h"

#include <ninfer/targets/deepseek_v4_1_flash/package.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer::targets;
using ninfer::ExpertHelperRoles;

namespace {
namespace fs = std::filesystem;

struct FakeDevice {
    std::string address;
    std::string max_speed;     // max_link_speed contents
    std::string width;         // current_link_width contents
    std::string current_speed; // current_link_speed contents, which the rule must ignore
};

void write(const fs::path& file, const std::string& text) {
    std::ofstream out(file);
    out << text << '\n';
    if (!out) { throw std::runtime_error("cannot write " + file.string()); }
}

// Creates root/devices/pci0000:00/<chain...> from the root port (first) to the GPU function
// (last), with a root/bus/pci/devices link for the GPU function as Linux provides. A device that
// already exists (a shared bridge) keeps its files.
void add_chain(const fs::path& root, const std::vector<FakeDevice>& chain) {
    fs::path dir = root / "devices" / "pci0000:00";
    for (const FakeDevice& device : chain) {
        dir /= device.address;
        if (fs::exists(dir)) { continue; }
        fs::create_directories(dir);
        if (!device.max_speed.empty()) { write(dir / "max_link_speed", device.max_speed); }
        if (!device.width.empty()) { write(dir / "current_link_width", device.width); }
        write(dir / "current_link_speed", device.current_speed);
    }
    fs::create_directories(root / "bus" / "pci" / "devices");
    fs::create_directory_symlink(dir, root / "bus" / "pci" / "devices" / chain.back().address);
}

constexpr const char kGen5[] = "32.0 GT/s PCIe", kGen4[] = "16.0 GT/s PCIe",
                     kGen3[] = "8.0 GT/s PCIe", kIdle[] = "2.5 GT/s PCIe";

// R9700 #1 on this host: root port 00:02.1, the chipset's two switches, the card's own switch.
std::vector<FakeDevice> chipset_chain(const std::string& card_port, const std::string& upstream,
                                      const std::string& downstream, const std::string& gpu) {
    return {
        {"0000:00:02.1", kGen5, "4", kGen4}, {"0000:03:00.0", kGen4, "4", kGen4},
        {"0000:04:08.0", kGen4, "4", kGen4}, {"0000:0a:00.0", kGen4, "4", kGen4},
        {card_port, kGen4, "4", kIdle},      {upstream, kGen5, "4", kIdle},
        {downstream, kGen5, "16", kGen5},    {gpu, kGen5, "16", kGen5},
    };
}

// An R9700 on a CPU root port with `width` trained lanes, behind its own switch at buses
// bus, bus + 1 and bus + 2 (the GPU function), given as two hex digits.
std::vector<FakeDevice> cpu_chain(const std::string& root_port, const std::string& width, int bus) {
    const auto address = [](int b) {
        char text[16];
        std::snprintf(text, sizeof(text), "0000:%02x:00.0", b);
        return std::string(text);
    };
    return {
        {root_port, kGen5, width, kIdle},
        {address(bus), kGen5, width, kIdle},
        {address(bus + 1), kGen5, "16", kGen5},
        {address(bus + 2), kGen5, "16", kGen5},
    };
}

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

template <class Error, class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const Error&) { return true; }
    return false;
}

bool reject_deepseek(const fs::path& root, const std::vector<std::string>& addresses,
                     std::optional<ExpertHelperRoles> role, std::string_view expected) {
    try {
        (void)validate_expert_helper_option(addresses, role, "deepseek-v4.1-flash", root);
    } catch (const std::invalid_argument& error) {
        return std::string_view(error.what()).find(expected) != std::string_view::npos;
    }
    return false;
}

class TempTree {
public:
    TempTree() {
        std::string pattern = (fs::temp_directory_path() / "ninfer-roles-XXXXXX").string();
        if (mkdtemp(pattern.data()) == nullptr) { throw std::runtime_error("mkdtemp failed"); }
        path_ = pattern;
    }

    TempTree(const TempTree&)            = delete;
    TempTree& operator=(const TempTree&) = delete;

    ~TempTree() {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
    }

    [[nodiscard]] const fs::path& path() const { return path_; }

private:
    fs::path path_;
};
} // namespace

int main() {
    try {
        const std::string chipset = "0000:13:00.0";
        {
            // Production: the 5090 on one Gen5 x8 half, R9700 #2 on the other (hot), R9700 #1
            // behind the chipset (cold).
            const TempTree tree;
            add_chain(tree.path(),
                      chipset_chain("0000:0b:08.0", "0000:11:00.0", "0000:12:00.0", chipset));
            add_chain(tree.path(),
                      {{"0000:00:01.1", kGen5, "8", kIdle}, {"0000:01:00.0", kGen5, "8", kIdle}});
            add_chain(tree.path(), cpu_chain("0000:00:01.3", "8", 0x2a));
            const std::string cpu = "0000:2c:00.0";
            const auto chip_path  = read_pci_link_path(tree.path(), chipset);
            check(chip_path.devices.size() == 8 &&
                      chip_path.devices.back().address == "0000:00:02.1",
                  "chipset path does not end at its root port");
            check(chip_path.capacity() == 160 * 4, "chipset path is not 16 GT/s x4");
            check(read_pci_link_path(tree.path(), cpu).capacity() == 320 * 8,
                  "bifurcated path is not 32 GT/s x8");
            // The 5090's startup link line: its path, and the current speed it trained (idle here).
            check(read_pci_link_path(tree.path(), "0000:01:00.0").capacity() == 320 * 8,
                  "the 5090's bifurcated path is not 32 GT/s x8");
            check(read_pci_current_link_speed(tree.path(), "0000:01:00.0") == 25,
                  "the 5090's current link speed is not read");
            check(throws<std::runtime_error>(
                      [&] { (void)read_pci_current_link_speed(tree.path(), "0000:99:00.0"); }),
                  "a missing current_link_speed is accepted");
            for (const auto rule : {ExpertHelperRoles::Auto, ExpertHelperRoles::Ordered}) {
                const std::vector<std::string> order{cpu, chipset};
                const auto roles = resolve_expert_helper_roles(tree.path(), order, rule);
                check(roles.hot == 0 && roles.cold() == 1 && !roles.shared_uplink,
                      "the CPU Gen5 x8 helper is not hot");
            }
            const std::vector<std::string> reversed{chipset, cpu};
            const auto roles =
                resolve_expert_helper_roles(tree.path(), reversed, ExpertHelperRoles::Auto);
            check(roles.hot == 1 && roles.cold() == 0, "auto depends on the address order");
            check(describe(roles, reversed)
                          .find("helper1=0000:2c:00.0 role=hot path-capacity=2560") !=
                      std::string::npos,
                  "describe does not name the hot helper and its capacity");
            check(throws<std::invalid_argument>([&] {
                      (void)resolve_expert_helper_roles(tree.path(), reversed,
                                                        ExpertHelperRoles::Ordered);
                  }),
                  "ordered accepted a chipset hot helper against a faster CPU path");
            const auto deepseek =
                validate_expert_helper_option(reversed, {}, "deepseek-v4.1-flash", tree.path());
            check(deepseek && deepseek->hot == 1 && deepseek->cold() == 0,
                  "DeepSeek did not admit a valid two-helper topology with the CPU helper hot");
            ninfer::EngineOptions options;
            options.ngram_table_path   = "engram.bin";
            options.expert_helper_pcis = reversed;
            for (const auto mode :
                 {ninfer::PrefillMode::Full, ninfer::PrefillMode::DecoderReplay}) {
                options.prefill_mode = mode;
                deepseek_v4_1_flash::Package::validate_options(options, tree.path());
            }
            check(reject_deepseek(tree.path(), reversed, ExpertHelperRoles::Ordered, "is slower"),
                  "DeepSeek accepted ordered roles with a slower hot helper");
            check(!validate_expert_helper_option({&chipset, 1}, {}, "deepseek-v4.1-flash",
                                                 tree.path()),
                  "DeepSeek one-helper startup unexpectedly resolved roles");
            check(reject_deepseek(tree.path(), {chipset, chipset}, {}, "given twice"),
                  "DeepSeek did not validate duplicates before topology discovery");
            // Gen3 x16 has the capacity of the Gen4 x8 minimum but not its link class.
            auto same_capacity         = cpu_chain("0000:00:01.4", "16", 0x30);
            same_capacity[0].max_speed = kGen3;
            same_capacity[1].max_speed = kGen3;
            add_chain(tree.path(), same_capacity);
            check(
                reject_deepseek(tree.path(), {"0000:32:00.0", chipset}, {}, "at least Gen4 x8 hot"),
                "DeepSeek accepted equal path capacity despite the wrong link class");
            // The deployed bifurcated slot, limited to Gen4 in firmware, is admitted.
            auto gen4_half         = cpu_chain("0000:00:01.7", "8", 0x70);
            gen4_half[0].max_speed = kGen4;
            gen4_half[1].max_speed = kGen4;
            add_chain(tree.path(), gen4_half);
            const std::vector<std::string> gen4_pair{"0000:72:00.0", chipset};
            check(validate_expert_helper_option(gen4_pair, {}, "deepseek-v4.1-flash", tree.path())
                      .has_value(),
                  "DeepSeek refused a Gen4 x8 hot helper");
            add_chain(tree.path(), cpu_chain("0000:00:01.5", "16", 0x40));
            add_chain(tree.path(), cpu_chain("0000:00:01.6", "8", 0x50));
            const std::vector<std::string> fast{"0000:42:00.0", "0000:52:00.0"};
            check(validate_expert_helper_option(fast, {}, "deepseek-v4.1-flash", tree.path())
                      .has_value(),
                  "DeepSeek refused independent paths faster than the minimum classes");
            add_chain(tree.path(), cpu_chain("0000:00:01.5", "16", 0x60));
            check(reject_deepseek(tree.path(), {"0000:42:00.0", "0000:62:00.0"}, {},
                                  "needs independent paths"),
                  "DeepSeek accepted a shared uplink whose devices both meet link minima");
        }
        {
            // Both cards behind the chipset: equal paths that share the uplink, so the first
            // address is hot under either rule.
            const TempTree tree;
            add_chain(tree.path(),
                      chipset_chain("0000:0b:08.0", "0000:11:00.0", "0000:12:00.0", chipset));
            add_chain(tree.path(), chipset_chain("0000:0b:0c.0", "0000:21:00.0", "0000:22:00.0",
                                                 "0000:23:00.0"));
            for (const auto rule : {ExpertHelperRoles::Auto, ExpertHelperRoles::Ordered}) {
                const std::vector<std::string> order{"0000:23:00.0", chipset};
                const auto roles = resolve_expert_helper_roles(tree.path(), order, rule);
                check(roles.hot == 0 && roles.shared_uplink, "a tie is not the first address");
                check(reject_deepseek(tree.path(), order, rule, "needs independent paths"),
                      "DeepSeek accepted two chipset paths instead of the bifurcated layout");
            }
        }
        {
            // Unreadable topology fails with the path named; the idle current speed is never read.
            const TempTree tree;
            auto chain     = chipset_chain("0000:0b:08.0", "0000:11:00.0", "0000:12:00.0", chipset);
            chain[3].width = "";
            add_chain(tree.path(), chain);
            auto unknown         = cpu_chain("0000:00:01.1", "8", 0x41);
            unknown[1].max_speed = "Unknown";
            add_chain(tree.path(), unknown);
            auto down     = cpu_chain("0000:00:01.2", "4", 0x51);
            down[0].width = "0";
            add_chain(tree.path(), down);
            bool named = false;
            try {
                (void)read_pci_link_path(tree.path(), chipset);
            } catch (const std::runtime_error& error) {
                named = std::string(error.what()).find("0000:0a:00.0/current_link_width") !=
                        std::string::npos;
            }
            check(named, "a missing width file was not reported with its path");
            check(throws<std::runtime_error>(
                      [&] { (void)read_pci_link_path(tree.path(), "0000:43:00.0"); }),
                  "an Unknown speed was accepted");
            check(throws<std::runtime_error>(
                      [&] { (void)read_pci_link_path(tree.path(), "0000:53:00.0"); }),
                  "a link with zero trained lanes was accepted");
            check(throws<std::runtime_error>(
                      [&] { (void)read_pci_link_path(tree.path(), "0000:99:00.0"); }),
                  "a missing device was accepted");
            const std::vector<std::string> same{chipset, chipset};
            check(throws<std::invalid_argument>([&] {
                      (void)resolve_expert_helper_roles(tree.path(), same, ExpertHelperRoles::Auto);
                  }),
                  "two equal addresses were accepted");
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    if (failures == 0) { std::printf("expert helper roles: ok\n"); }
    return failures == 0 ? 0 : 1;
}
