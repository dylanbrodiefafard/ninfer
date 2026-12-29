#include "core/kfd_queue_evictions.h"

#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

namespace ninfer {
namespace {

// A whole field of digits in `base`.
template <class Integer = std::uint32_t>
[[nodiscard]] std::optional<Integer> number(std::string_view text, int base) noexcept {
    Integer value           = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (error != std::errc{} || end != text.data() + text.size()) { return std::nullopt; }
    return value;
}

// The KFD ID of the GPU at `pci`, from the topology node whose properties name its PCI domain and
// its location, bus << 8 | device << 3 | function. 0, which is a CPU node's ID, when none does.
[[nodiscard]] std::uint32_t gpu_id_at(std::string_view pci) {
    if (pci.size() != 12) { return 0; }
    const auto domain   = number(pci.substr(0, 4), 16);
    const auto bus      = number(pci.substr(5, 2), 16);
    const auto device   = number(pci.substr(8, 2), 16);
    const auto function = number(pci.substr(11, 1), 16);
    if (!domain || !bus || !device || !function) { return 0; }
    const std::uint64_t location = std::uint64_t{*bus} << 8 | *device << 3 | *function;

    std::error_code error;
    for (std::filesystem::directory_iterator node("/sys/class/kfd/kfd/topology/nodes", error), end;
         !error && node != end; node.increment(error)) {
        std::ifstream properties(node->path() / "properties");
        std::optional<std::uint64_t> node_domain, node_location;
        std::string name;
        std::uint64_t value = 0;
        while (properties >> name >> value) {
            if (name == "domain") { node_domain = value; }
            if (name == "location_id") { node_location = value; }
        }
        std::uint32_t gpu_id = 0;
        if (node_domain == std::uint64_t{*domain} && node_location == location &&
            std::ifstream(node->path() / "gpu_id") >> gpu_id && gpu_id != 0) {
            return gpu_id;
        }
    }
    return 0;
}

// The stream of the GPU's queue eviction and restore events, closed on exec, or -1.
[[nodiscard]] int open_event_stream(std::uint32_t gpu_id) noexcept {
    const int kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (kfd < 0) { return -1; }
    kfd_ioctl_smi_events_args request{.gpuid = gpu_id, .anon_fd = 0};
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg): the driver's ioctl interface.
    const int status = ioctl(kfd, AMDKFD_IOC_SMI_EVENTS, &request);
    // The stream is a file of its own: kfd_smi_event_open keeps only the device in its client, and
    // neither reading nor releasing the stream uses the /dev/kfd file that created it.
    static_cast<void>(close(kfd));
    if (status != 0) { return -1; }
    const int stream           = static_cast<int>(request.anon_fd);
    const std::uint64_t events = KFD_SMI_EVENT_MASK_FROM_INDEX(KFD_SMI_EVENT_QUEUE_EVICTION) |
                                 KFD_SMI_EVENT_MASK_FROM_INDEX(KFD_SMI_EVENT_QUEUE_RESTORE);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg): fcntl takes its argument by varargs.
    if (fcntl(stream, F_SETFD, FD_CLOEXEC) != 0 ||
        write(stream, &events, sizeof events) != static_cast<ssize_t>(sizeof events)) {
        static_cast<void>(close(stream));
        return -1;
    }
    return stream;
}

// The next field of a line whose fields one space separates; `line` keeps the rest.
[[nodiscard]] std::string_view next_field(std::string_view& line) noexcept {
    const std::size_t space      = line.find(' ');
    const std::string_view field = line.substr(0, space);
    line.remove_prefix(space == std::string_view::npos ? line.size() : space + 1);
    return field;
}

} // namespace

std::string kfd_queue_stop_notice_text(const KfdQueueStopNotice& notice) {
    // KFD_QUEUE_EVICTION_TRIGGERS, in order.
    constexpr std::array<std::string_view, 6> kTriggers{
        "svm", "userptr", "ttm", "suspend", "criu-checkpoint", "criu-restore"};
    const std::string trigger = notice.trigger < kTriggers.size()
                                    ? std::string(kTriggers.at(notice.trigger))
                                    : std::to_string(notice.trigger);
    const auto tenths =
        std::chrono::duration_cast<std::chrono::milliseconds>(notice.duration).count() / 100;
    return std::string(notice.kind == KfdQueueStopNotice::Kind::Ended
                           ? "stopped the helper's queues for "
                           : "has kept the helper's queues stopped for ") +
           std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " s (trigger " +
           trigger + ")";
}

// Both lines begin with the event's number in hexadecimal, the driver's time in ns and "-<pid>"
// (kfd_smi_event_add with KFD_EVENT_FMT_QUEUE_EVICTION and KFD_EVENT_FMT_QUEUE_RESTORE):
//   "9 <time> -<pid> <node, hexadecimal> <trigger, decimal>"   an eviction
//   "a <time> -<pid> <node, hexadecimal> <0 or R>"             a restore; R: put off, not done
void KfdQueueEvents::line(std::string_view line,
                          std::chrono::steady_clock::time_point now) noexcept {
    const auto event               = number(next_field(line), 16);
    const auto time_ns             = number<std::int64_t>(next_field(line), 10);
    const std::string_view process = next_field(line);
    static_cast<void>(next_field(line));
    const std::string_view last = next_field(line);
    if (!event || !time_ns || process.empty() || process.front() != '-' || !line.empty() ||
        number(process.substr(1), 10) != pid_) {
        return;
    }
    if (*event == KFD_SMI_EVENT_QUEUE_EVICTION) {
        const auto trigger = number(last, 10);
        if (!trigger) { return; }
        ++(*trigger == KFD_QUEUE_EVICTION_TRIGGER_USERPTR ? counts_.userptr : counts_.other);
        if (open_suspend_ + open_other_ == 0) {
            stop_          = {.since = now, .suspended_since = std::nullopt};
            first_trigger_ = *trigger;
            first_ns_      = *time_ns;
            lasting_noted_ = false;
        }
        if (*trigger != KFD_QUEUE_EVICTION_TRIGGER_SUSPEND) {
            ++open_other_;
        } else if (open_suspend_++ == 0) {
            stop_.suspended_since = now;
        }
    } else if (*event == KFD_SMI_EVENT_QUEUE_RESTORE && last == "0") {
        // A restore without an open eviction answers one from before the stream or before a read
        // of a full store.
        if (open_suspend_ != 0) {
            if (--open_suspend_ == 0) { stop_.suspended_since.reset(); }
        } else if (open_other_ != 0) {
            --open_other_;
        } else {
            return;
        }
        const std::chrono::nanoseconds duration{*time_ns - first_ns_};
        if (open_suspend_ + open_other_ == 0 && duration >= kKfdEndedStopNoticeBound &&
            ended_count_ < ended_.size()) {
            ended_.at(ended_count_++) = {.kind     = KfdQueueStopNotice::Kind::Ended,
                                         .trigger  = first_trigger_,
                                         .duration = duration};
        }
    }
}

void KfdQueueEvents::read(std::string_view text,
                          std::chrono::steady_clock::time_point now) noexcept {
    const bool full = text.size() > kFullStoreBytes;
    for (std::size_t end = text.find('\n'); end != std::string_view::npos; end = text.find('\n')) {
        const std::string_view tail = text.substr(0, end);
        if (partial_bytes_ == 0 && !partial_overflow_) {
            line(tail, now);
        } else if (!partial_overflow_ && tail.size() <= partial_.size() - partial_bytes_) {
            std::copy_n(tail.begin(), tail.size(), partial_.begin() + partial_bytes_);
            line({partial_.data(), partial_bytes_ + tail.size()}, now);
        }
        partial_bytes_    = 0;
        partial_overflow_ = false;
        text.remove_prefix(end + 1);
    }
    if (text.size() > partial_.size() - partial_bytes_) {
        partial_overflow_ = true;
    } else {
        std::copy_n(text.begin(), text.size(), partial_.begin() + partial_bytes_);
        partial_bytes_ += text.size();
    }
    if (full) { open_suspend_ = open_other_ = 0; }
}

std::optional<KfdQueueStopNotice>
KfdQueueEvents::take_notice(std::chrono::steady_clock::time_point now) noexcept {
    if (ended_count_ != 0) {
        const KfdQueueStopNotice notice = ended_.front();
        std::shift_left(ended_.begin(), ended_.begin() + ended_count_--, 1);
        return notice;
    }
    if (open_suspend_ + open_other_ == 0 || lasting_noted_ ||
        now - stop_.since < kKfdLastingStopNoticeBound) {
        return std::nullopt;
    }
    lasting_noted_ = true;
    return KfdQueueStopNotice{.kind     = KfdQueueStopNotice::Kind::Lasting,
                              .trigger  = first_trigger_,
                              .duration = now - stop_.since};
}

KfdQueueEvictions::KfdQueueEvictions(std::string_view pci) noexcept
    : events_(static_cast<std::uint32_t>(getpid())) {
    try {
        pci_                       = pci;
        const std::uint32_t gpu_id = gpu_id_at(pci);
        if (gpu_id != 0) { stream_ = open_event_stream(gpu_id); }
    } catch (...) {
        // Allocation or filesystem failure while looking for the node: the counts stay absent.
        stream_ = -1;
    }
}

KfdQueueEvictions::~KfdQueueEvictions() { close_stream(); }

void KfdQueueEvictions::close_stream() noexcept {
    if (stream_ >= 0) { static_cast<void>(close(stream_)); }
    stream_ = -1;
}

bool KfdQueueEvictions::read_events(std::chrono::steady_clock::time_point now) noexcept {
    if (stream_ < 0) { return false; }
    pollfd ready{.fd = stream_, .events = POLLIN, .revents = 0};
    while (poll(&ready, 1, 0) > 0) {
        std::array<char, KfdQueueEvents::kStoreBytes> text{};
        // The driver's read never waits: without a stored event it fails with EAGAIN. It can also
        // fail for want of kernel memory; the events stay stored.
        // NOLINTNEXTLINE(clang-analyzer-unix.BlockInCriticalSection)
        const ssize_t bytes = ::read(stream_, text.data(), text.size());
        if (bytes < 0 && (errno == EAGAIN || errno == EINTR || errno == ENOMEM)) { break; }
        if (bytes <= 0) {
            close_stream();
            return false;
        }
        events_.read({text.data(), static_cast<std::size_t>(bytes)}, now);
    }
    while (const std::optional<KfdQueueStopNotice> notice = events_.take_notice(now)) {
        try {
            std::fprintf(stderr, "expert helper %s: the kernel %s\n", pci_.c_str(),
                         kfd_queue_stop_notice_text(*notice).c_str());
        } catch (...) { // NOLINT(bugprone-empty-catch): a notice is not worth a failure.
        }
    }
    return true;
}

std::optional<KfdQueueEvictionCounts> KfdQueueEvictions::count() noexcept {
    const std::lock_guard lock(mutex_);
    if (!read_events(std::chrono::steady_clock::now())) { return std::nullopt; }
    return events_.counts();
}

std::optional<KfdQueueStop>
KfdQueueEvictions::stop(std::chrono::steady_clock::time_point now) noexcept {
    const std::lock_guard lock(mutex_);
    if (!read_events(now)) { return std::nullopt; }
    return events_.stop();
}

bool KfdQueueEvictions::readable() noexcept {
    const std::lock_guard lock(mutex_);
    return stream_ >= 0;
}

} // namespace ninfer
