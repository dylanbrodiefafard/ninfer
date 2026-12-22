// Which host memory lets the kernel pause the R9700 queues? Helper cards only; no CUDA, no root.
//
//   probe run <shmem|anon|gtt> <none|buffer|all> <none|buffer|rocr> <seconds>
//       Runs small kernels on every visible card over 184 MiB of host memory per card and prints
//       each queue pause with the driver's own reason (0 SVM, 1 USERPTR, 2 TTM).
//       shmem = what cudaHostAlloc gives the mailbox today, anon = private anonymous memory,
//       gtt = no registered buffer at all, so only ROCr's own memory is left.
//       Pins: buffer = pin the registered buffers like the NVIDIA driver does (long-term GUP pin,
//       here through io_uring), all = also pin ROCr's own mappings.
//       Reclaim, once a second, of this process's memory only: buffer = the registered buffers,
//       rocr = ROCr's own mappings. It takes the kernel's ordinary reclaim path for those pages
//       (MADV_PAGEOUT), needs no pressure on the host and ignores the huge-page settings.
//   probe compact <GiB> <seconds> <floor GiB>
//       Fragments memory of its own and then collapses it into huge pages (MADV_COLLAPSE), which
//       compacts the host in this process even with transparent_hugepage/defrag=never.
//       Stops when MemAvailable would fall below the floor.
//
// Hold the R9700 lock for every run:
//   flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock ./probe run ...
// `compact` slows the whole host and stops exposed queues of every process: never beside
// production or a timed run (out/tmp-prod/TIMED-RUN), and with a floor of at least 30 GiB.
//
// ROCr variants are chosen by environment: HSA_USE_SVM=0, HSA_USERPTR_FOR_PAGED_MEM=0.
// Build: g++ -O2 -std=c++20 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/core-10.0/include
//        kfd_evict_probe.cpp -L/opt/rocm/core-10.0/lib -lamdhip64 -lhiprtc
//        -Wl,-rpath,/opt/rocm/core-10.0/lib -o probe
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <linux/io_uring.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <poll.h>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

using Clock                 = std::chrono::steady_clock;
constexpr std::size_t kPage = 4096, kBuffer = 193102464; // the production mailbox size
constexpr std::size_t kGiB = std::size_t{1} << 30, kMiB2 = std::size_t{2} << 20;

[[noreturn]] void die(const std::string& what) {
    std::fprintf(stderr, "FAILED %s (errno %s)\n", what.c_str(), std::strerror(errno));
    std::_Exit(1);
}

void hip(hipError_t s, const char* what) {
    if (s != hipSuccess) { die(std::string(what) + ": " + hipGetErrorString(s)); }
}

std::map<std::string, long long> counters(const char* path) {
    std::map<std::string, long long> out;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string key;
        long long value = 0;
        if (s >> key >> value) { out[key] = value; }
    }
    return out;
}

long long available_gib() { return counters("/proc/meminfo")["MemAvailable:"] >> 20; }

struct Smi {
    std::uint32_t gpuid, anon_fd;
};

struct Card {
    std::string gpuid;
    int events = -1;
};

std::vector<Card> open_events() {
    // KFD lists a process under its host PID, so run this on the host or with --pid=host.
    const std::string root = "/sys/class/kfd/kfd/proc/" + std::to_string(getpid());
    const int kfd          = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (kfd < 0) { die("open /dev/kfd"); }
    std::vector<Card> cards;
    for (const auto& e : std::filesystem::directory_iterator(root)) {
        const auto name = e.path().filename().string();
        if (!name.starts_with("stats_")) { continue; }
        Card c{name.substr(6)};
        Smi args{static_cast<std::uint32_t>(std::stoul(c.gpuid)), 0};
        if (ioctl(kfd, _IOWR('K', 0x1F, Smi), &args) != 0) { die("KFD SMI events"); }
        c.events                 = static_cast<int>(args.anon_fd);
        const std::uint64_t mask = (1ULL << 8) | (1ULL << 9); // queue eviction, queue restore
        if (write(c.events, &mask, sizeof mask) != sizeof mask) { die("enable SMI events"); }
        cards.push_back(c);
    }
    if (cards.empty()) { die("no card under " + root); }
    return cards;
}

long long evicted_ms(const Card& c) {
    long long v = -1;
    std::ifstream("/sys/class/kfd/kfd/proc/" + std::to_string(getpid()) + "/stats_" + c.gpuid +
                  "/evicted_ms") >>
        v;
    return v;
}

// Long-term pins, as pin_user_pages(FOLL_LONGTERM) in the NVIDIA driver takes them.
void pin(const std::vector<iovec>& ranges) {
    std::vector<iovec> parts;
    for (auto r : ranges) {
        for (std::size_t at = 0; at < r.iov_len; at += kGiB) {
            parts.push_back({static_cast<char*>(r.iov_base) + at, std::min(kGiB, r.iov_len - at)});
        }
    }
    io_uring_params p{};
    const auto fd = static_cast<int>(syscall(SYS_io_uring_setup, 4, &p));
    if (fd < 0) { die("io_uring_setup"); }
    if (syscall(SYS_io_uring_register, fd, IORING_REGISTER_BUFFERS, parts.data(), parts.size())) {
        die("pin buffers (memlock limit?)");
    }
    std::printf("PINNED %zu ranges\n", parts.size()); // the open ring keeps the pins
}

// ROCr's own host mappings that the kernel can unmap: context-save areas (private anonymous,
// marked "do not fork") and paged pools (shared anonymous). Driver buffers do not appear here.
std::vector<iovec> rocr_ranges(const std::vector<void*>& own) {
    std::vector<iovec> out;
    std::ifstream in("/proc/self/smaps");
    std::string line;
    unsigned long a = 0, b = 0;
    bool anonymous = false, shared = false;
    while (std::getline(in, line)) {
        unsigned long x = 0, y = 0, off = 0, inode = 0;
        char perm[8] = {}, dev[16] = {}, name[256] = {};
        const int n = std::sscanf(line.c_str(), "%lx-%lx %7s %lx %15s %lu %255s", &x, &y, perm,
                                  &off, dev, &inode, name);
        if (n >= 6) {
            a = x, b = y;
            anonymous = n == 6 && std::strcmp(perm, "rw-p") == 0;
            shared    = std::strcmp(perm, "rw-s") == 0 && std::strcmp(name, "/dev/zero") == 0;
        } else if (line.starts_with("VmFlags:") &&
                   (shared || (anonymous && line.find(" dc") != std::string::npos)) &&
                   std::find(own.begin(), own.end(), reinterpret_cast<void*>(a)) == own.end()) {
            out.push_back({reinterpret_cast<void*>(a), b - a});
        }
    }
    return out;
}

// A buffer between two inaccessible pages, so that its mapping never merges with a neighbour.
void* map_buffer(int kind) {
    auto* p = static_cast<char*>(
        mmap(nullptr, kBuffer + 2 * kPage, PROT_NONE, kind | MAP_ANONYMOUS, -1, 0));
    if (p == MAP_FAILED || mprotect(p + kPage, kBuffer, PROT_READ | PROT_WRITE) != 0) {
        die("map buffer");
    }
    return p + kPage;
}

constexpr const char* kSource = R"(
extern "C" __attribute__((global)) void touch(volatile unsigned* p, unsigned pages, unsigned seq) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pages) { p[i * 1024u] = p[i * 1024u + 1u] + seq; }
})";

struct Device {
    std::vector<hipStream_t> streams;
    hipFunction_t touch = nullptr;
    void *host = nullptr, *alias = nullptr;
};

int run(const std::string& backing, const std::string& pins, const std::string& reclaim,
        int seconds) {
    if ((backing != "shmem" && backing != "anon" && backing != "gtt") ||
        (pins != "none" && pins != "buffer" && pins != "all") ||
        (reclaim != "none" && reclaim != "buffer" && reclaim != "rocr")) {
        die("unknown backing, pin or reclaim mode");
    }
    int count = 0;
    hip(hipGetDeviceCount(&count), "devices");
    std::vector<Device> devices(static_cast<std::size_t>(count));
    std::vector<iovec> to_pin;
    std::vector<void*> own;
    for (int d = 0; d < count; ++d) {
        auto& dev = devices[static_cast<std::size_t>(d)];
        hip(hipSetDevice(d), "set device");
        hipDeviceProp_t prop{};
        hip(hipGetDeviceProperties(&prop, d), "properties");
        std::printf("DEVICE %d %s bus=%02x %s\n", d, prop.name, prop.pciBusID, prop.gcnArchName);
        if (std::string(prop.gcnArchName).find("gfx1201") == std::string::npos) {
            die("not an R9700: set HIP_VISIBLE_DEVICES");
        }
        hiprtcProgram program{};
        const std::string arch = std::string("--offload-arch=") + prop.gcnArchName;
        const char* options[]  = {arch.c_str()};
        if (hiprtcCreateProgram(&program, kSource, "touch", 0, nullptr, nullptr) !=
                HIPRTC_SUCCESS ||
            hiprtcCompileProgram(program, 1, options) != HIPRTC_SUCCESS) {
            die("compile kernel");
        }
        std::size_t size = 0;
        hiprtcGetCodeSize(program, &size);
        std::vector<char> code(size);
        hiprtcGetCode(program, code.data());
        hipModule_t module{};
        hip(hipModuleLoadData(&module, code.data()), "load kernel");
        hip(hipModuleGetFunction(&dev.touch, module, "touch"), "find kernel");
        dev.streams.resize(4); // four hardware queues, close to production
        for (auto& s : dev.streams) { hip(hipStreamCreate(&s), "stream"); }
        if (backing == "gtt") {
            // Device memory: the only host memory left is ROCr's own.
            hip(hipMalloc(&dev.alias, kBuffer), "device buffer");
            continue;
        }
        dev.host = map_buffer(backing == "shmem" ? MAP_SHARED : MAP_PRIVATE);
        if (madvise(dev.host, kBuffer, MADV_DONTFORK) != 0) { die("MADV_DONTFORK"); }
        std::memset(dev.host, 0, kBuffer);
        own.push_back(dev.host);
        to_pin.push_back({dev.host, kBuffer});
        hip(hipHostRegister(dev.host, kBuffer, hipHostRegisterMapped), "register");
        hip(hipHostGetDevicePointer(&dev.alias, dev.host, 0), "alias");
    }
    const auto pages = static_cast<unsigned>(kBuffer / kPage);
    unsigned seq     = 0;
    const auto round = [&] {
        ++seq;
        for (std::size_t d = 0; d < devices.size(); ++d) {
            auto& dev = devices[d];
            hip(hipSetDevice(static_cast<int>(d)), "set device");
            const auto s = dev.streams[seq % dev.streams.size()];
            void* args[] = {&dev.alias, const_cast<unsigned*>(&pages), &seq};
            hip(hipModuleLaunchKernel(dev.touch, (pages + 255) / 256, 1, 1, 256, 1, 1, 0, s, args,
                                      nullptr),
                "launch");
        }
        for (auto& dev : devices) {
            hip(hipStreamSynchronize(dev.streams[seq % dev.streams.size()]), "wait");
        }
    };
    for (int i = 0; i < 16; ++i) { round(); } // creates every queue and its save area
    const auto areas       = rocr_ranges(own);
    std::size_t rocr_bytes = 0;
    for (const auto& r : areas) { rocr_bytes += r.iov_len; }
    // Near 0 when ROCr keeps its memory in driver buffers.
    std::printf("ROCR ranges=%zu MiB=%zu\n", areas.size(), rocr_bytes >> 20);
    auto target = reclaim == "buffer" ? to_pin : reclaim == "rocr" ? areas : std::vector<iovec>{};
    if (reclaim == "rocr") { // unpinned, so it really swaps: one page is enough for a pause
        for (auto& r : target) { r.iov_len = std::min(r.iov_len, std::size_t{1} << 20); }
    }
    if (reclaim != "none" && target.empty()) { std::puts("NOTE nothing to reclaim"); }
    if (pins == "none") { to_pin.clear(); }
    if (pins == "all") { to_pin.insert(to_pin.end(), areas.begin(), areas.end()); }
    if (!to_pin.empty()) { pin(to_pin); }

    const auto cards = open_events();
    std::vector<long long> first;
    for (const auto& c : cards) { first.push_back(evicted_ms(c)); }
    const auto vm0 = counters("/proc/vmstat");
    std::map<int, long long> reasons;
    long long restores = 0, retries = 0, rounds = 0, slow = 0;
    double worst = 0;
    std::printf("READY pid=%d: start the compaction load now\n", getpid());
    std::fflush(stdout);
    const auto end    = Clock::now() + std::chrono::seconds(seconds);
    auto next_reclaim = Clock::now();
    while (Clock::now() < end) {
        const auto t = Clock::now();
        if (t >= next_reclaim) {
            next_reclaim = t + std::chrono::seconds(1);
            for (const auto& r : target) {
                if (madvise(r.iov_base, r.iov_len, MADV_PAGEOUT) != 0) { die("MADV_PAGEOUT"); }
            }
        }
        round();
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        ++rounds;
        slow += ms > 100;
        if (ms > worst) { worst = ms; }
        for (const auto& c : cards) {
            pollfd p{c.events, POLLIN, 0};
            while (poll(&p, 1, 0) > 0 && (p.revents & POLLIN) != 0) {
                char text[4096];
                const auto n = read(c.events, text, sizeof text - 1);
                if (n <= 0) { break; }
                text[n] = 0;
                std::istringstream lines(text);
                std::string line;
                while (std::getline(lines, line)) {
                    unsigned event = 0, node = 0;
                    long long ns = 0;
                    int pid      = 0;
                    char last[8] = {};
                    if (std::sscanf(line.c_str(), "%x %lld -%d %x %7s", &event, &ns, &pid, &node,
                                    last) != 5) {
                        continue;
                    }
                    if (event == 9) { ++reasons[std::atoi(last)]; }
                    if (event == 10) { ++(last[0] == 'R' ? retries : restores); }
                }
            }
        }
    }
    const auto vm1 = counters("/proc/vmstat");
    std::printf("RESULT backing=%s pins=%s reclaim=%s rounds=%lld worst_ms=%.1f over_100ms=%lld\n",
                backing.c_str(), pins.c_str(), reclaim.c_str(), rounds, worst, slow);
    for (std::size_t i = 0; i < cards.size(); ++i) {
        std::printf("  card %s evicted_ms +%lld\n", cards[i].gpuid.c_str(),
                    evicted_ms(cards[i]) - first[i]);
    }
    std::printf("  pauses: SVM %lld USERPTR %lld TTM %lld; restores %lld retries %lld\n",
                reasons[0], reasons[1], reasons[2], restores, retries);
    // Without compaction or reclaim in the window a zero above proves nothing.
    for (const char* k : {"compact_stall", "compact_isolated", "pgmigrate_success",
                          "pgmigrate_fail", "pswpout", "pgscan_direct"}) {
        std::printf("  host %s +%lld\n", k, vm1.at(k) - vm0.at(k));
    }
    std::fflush(stdout);
    std::_Exit(0); // the driver takes everything down with the process
}

int compact(std::size_t gib, int seconds, long long floor_gib) {
    std::vector<char*> blocks;
    for (std::size_t g = 0; g < gib && available_gib() > floor_gib + 1; ++g) {
        auto* p = static_cast<char*>(
            mmap(nullptr, kGiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (p == MAP_FAILED) { die("mmap filler"); }
        madvise(p, kGiB, MADV_NOHUGEPAGE);
        for (std::size_t at = 0; at < kGiB; at += kPage) { p[at] = 1; }
        blocks.push_back(p);
    }
    for (auto* p : blocks) { // free every second page: much free memory, no free 2 MiB block
        for (std::size_t at = 0; at < kGiB; at += 2 * kPage) {
            madvise(p + at, kPage, MADV_DONTNEED);
        }
    }
    std::printf("LOAD filled %zu GiB, available %lld GiB, free %lld GiB\n", blocks.size(),
                available_gib(), counters("/proc/meminfo")["MemFree:"] >> 20);
    // Free 2 MiB blocks, the last two columns, are used up before the kernel has to compact.
    std::ifstream buddies("/proc/buddyinfo");
    for (std::string line; std::getline(buddies, line);) { std::printf("LOAD %s\n", line.c_str()); }
    std::fflush(stdout);
    const auto end  = Clock::now() + std::chrono::seconds(seconds);
    long long asked = 0, made = 0;
    while (Clock::now() < end && available_gib() > floor_gib + 1) {
        auto* p = static_cast<char*>(
            mmap(nullptr, kGiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (p == MAP_FAILED) { die("mmap huge"); }
        // Base pages first: with enabled=madvise a plain mapping gets no huge pages by itself.
        for (std::size_t at = 0; at < kGiB; at += kPage) { p[at] = 1; }
        const auto a = reinterpret_cast<std::uintptr_t>(p);
        for (auto at = (a + kMiB2 - 1) / kMiB2 * kMiB2; at + kMiB2 <= a + kGiB; at += kMiB2) {
            ++asked;
            made += madvise(reinterpret_cast<void*>(at), kMiB2, MADV_COLLAPSE) == 0;
        }
        // The region stays: freed, it would serve the next one with ready huge pages.
    }
    std::printf("LOAD huge pages made %lld of %lld, available %lld GiB\n", made, asked,
                available_gib());
    return 0;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "run" && argc == 6) { return run(argv[2], argv[3], argv[4], std::atoi(argv[5])); }
    if (mode == "compact" && argc == 5) {
        return compact(std::strtoul(argv[2], nullptr, 10), std::atoi(argv[3]), std::atoll(argv[4]));
    }
    std::fprintf(
        stderr, "usage: probe run <shmem|anon|gtt> <none|buffer|all> <none|buffer|rocr> <seconds>\n"
                "       probe compact <GiB> <seconds> <floor GiB>\n");
    return 64;
}
