#pragma once

// How often the AMD compute driver (KFD) stops this process's queues on one GPU, why, and whether
// it has started them again.

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

namespace ninfer {

// Queue evictions by the driver's trigger (KFD_QUEUE_EVICTION_TRIGGERS of linux/kfd_ioctl.h).
struct KfdQueueEvictionCounts {
    // KFD_QUEUE_EVICTION_TRIGGER_USERPTR: the kernel invalidated host pages of a range that the
    // card maps through a registration (amdgpu_amdkfd_evict_userptr), as when it unmaps or moves
    // one of them.
    std::uint64_t userptr = 0;
    // Every other trigger: SVM range migration, a TTM buffer move, GPU suspend, CRIU. None of them
    // says that registered host memory moved.
    std::uint64_t other = 0;

    friend bool operator==(const KfdQueueEvictionCounts&, const KfdQueueEvictionCounts&) = default;
};

// Queues that the driver has stopped and not started again.
struct KfdQueueStop {
    // When a reader of the events first found the queues stopped. The stop itself is older by at
    // most the time since the reader before it.
    std::chrono::steady_clock::time_point since;
    // Set while an eviction with the trigger KFD_QUEUE_EVICTION_TRIGGER_SUSPEND is unrestored
    // (an AMD GPU of the host was reset or suspended, kfd_suspend_all_processes): when a reader
    // first found that.
    std::optional<std::chrono::steady_clock::time_point> suspended_since;

    friend bool operator==(const KfdQueueStop&, const KfdQueueStop&) = default;
};

// How long a suspend eviction may stay unrestored before it counts as final. The driver restores
// one in the call path that made it or not at all: a system suspend restores the queues before a
// user thread runs again, the reset of one SDMA queue of any AMD GPU of the host suspends every
// compute process on every card and restores them one after another when the queue is reset, and
// the full reset of a GPU never restores them (kgd2kfd_post_reset). The bound covers the SDMA
// path with a wide margin: a late exit costs seconds, a false one every chat.
inline constexpr std::chrono::seconds kKfdSuspendRestoreBound{10};

// True when the stop holds a suspend eviction that has been unrestored for
// kKfdSuspendRestoreBound and, in all that time, nothing that needs running queues was seen
// (`progress` is the last time something was; time_point::min() when the caller has no such
// evidence). No other stop is ever lost by this rule, however long it lasts: the driver retries
// the restore of a userptr or buffer-move eviction for as long as it takes.
[[nodiscard]] constexpr bool kfd_suspend_lost(const KfdQueueStop& stop,
                                              std::chrono::steady_clock::time_point progress,
                                              std::chrono::steady_clock::time_point now) noexcept {
    return stop.suspended_since && now - *stop.suspended_since >= kKfdSuspendRestoreBound &&
           (progress == std::chrono::steady_clock::time_point::min() ||
            now - progress >= kKfdSuspendRestoreBound);
}

// The cause of a lost suspend, for the message of the failure.
inline constexpr std::string_view kKfdSuspendLossText =
    "the kernel suspended the helper's queues and never restored them: an AMD GPU on this host "
    "was reset or suspended";

// A stop long enough to explain a stall, for one line in the log.
struct KfdQueueStopNotice {
    // Ended: the queues run again after `duration`, by the driver's clock. Lasting: they are still
    // stopped `duration` after a reader first found them stopped; once per stop.
    enum class Kind : std::uint8_t { Ended, Lasting };

    Kind kind             = Kind::Ended;
    std::uint32_t trigger = 0; // of the stop's first eviction (KFD_QUEUE_EVICTION_TRIGGERS)
    std::chrono::nanoseconds duration{};

    friend bool operator==(const KfdQueueStopNotice&, const KfdQueueStopNotice&) = default;
};

// Stops that ended are noted from this duration on, and lasting ones at this age.
inline constexpr std::chrono::seconds kKfdEndedStopNoticeBound{1};
inline constexpr std::chrono::seconds kKfdLastingStopNoticeBound{10};

// "stopped the helper's queues for 3.2 s (trigger userptr)" or "has kept the helper's queues
// stopped for 10.0 s (trigger ttm)", behind "the kernel ".
[[nodiscard]] std::string kfd_queue_stop_notice_text(const KfdQueueStopNotice& notice);

/**
 * The state that the driver's eviction and restore events of one process on one GPU add up to
 * (KFD_SMI_EVENT_QUEUE_EVICTION and KFD_SMI_EVENT_QUEUE_RESTORE of linux/kfd_ioctl.h). It owns no
 * stream: what each read of the event stream returns is given to it, in order.
 *
 * The driver counts evictions per process and GPU and runs the queues again when as many restores
 * have followed (qpd->evicted, kfd_device_queue_manager.c), and it writes one event per eviction
 * and per restore, each restore after its eviction. The queues are therefore stopped while more
 * evictions than restores were read. A restore event that only announces a later attempt (its
 * last field is 'R') restores nothing. Events of other processes are ignored, as are lines that
 * are neither event.
 *
 * A restore does not say which eviction it ends. Open evictions are counted in two classes,
 * suspend and every other trigger, and a restore closes an open suspend eviction first. With both
 * kinds open this may close the suspend although the driver ended the other one, after which a
 * suspend that is never restored is not reported as one; it can never keep a suspend open that
 * the driver restored, which is the error that would end a healthy process (kfd_suspend_lost).
 */
class KfdQueueEvents {
public:
    // The driver's store of unread events of one stream (KFD_MAX_KFIFO_SIZE of kfd_smi_events.c).
    // A read of this size returns all of it.
    static constexpr std::size_t kStoreBytes = 8192;
    // The driver drops an event that does not fit its store, and no event is longer than
    // KFD_SMI_EVENT_MSG_SIZE (96) bytes. A read that returns more than this many bytes found a
    // store that may have dropped events.
    static constexpr std::size_t kFullStoreBytes = kStoreBytes - 96;

    // `pid` is the process's ID as it sees itself (getpid), which is what the driver writes.
    explicit KfdQueueEvents(std::uint32_t pid) noexcept : pid_(pid) {}

    // What one read of the stream returned at `now`, with a buffer of at least kStoreBytes; it may
    // end inside a line. After a read of more than kFullStoreBytes a restore may be missing, after
    // which a stop would never seem to end: the stop state is then unknown and taken as running,
    // so that only later events report a stop.
    void read(std::string_view text, std::chrono::steady_clock::time_point now) noexcept;

    [[nodiscard]] const KfdQueueEvictionCounts& counts() const noexcept { return counts_; }

    [[nodiscard]] std::optional<KfdQueueStop> stop() const noexcept {
        return open_suspend_ + open_other_ == 0 ? std::nullopt : std::optional<KfdQueueStop>(stop_);
    }

    // The next notice that is due at `now`, oldest first, or nothing. Each is returned once. A few
    // ended stops are kept between two calls; further ones are not noted.
    [[nodiscard]] std::optional<KfdQueueStopNotice>
    take_notice(std::chrono::steady_clock::time_point now) noexcept;

private:
    void line(std::string_view line, std::chrono::steady_clock::time_point now) noexcept;

    std::uint32_t pid_;
    KfdQueueEvictionCounts counts_;
    // Evictions read minus the restores attributed to them, by class; never below 0.
    std::uint64_t open_suspend_ = 0, open_other_ = 0;
    KfdQueueStop stop_; // meaningful while an eviction is open
    // Of the present stop: its first eviction's trigger and driver time, and whether its Lasting
    // notice was taken.
    std::uint32_t first_trigger_ = 0;
    std::int64_t first_ns_       = 0;
    bool lasting_noted_          = false;
    std::array<KfdQueueStopNotice, 4> ended_{};
    std::size_t ended_count_ = 0;
    // The start of an event line whose end the last read did not hold.
    std::array<char, 128> partial_{};
    std::size_t partial_bytes_ = 0;
    bool partial_overflow_     = false; // the line is longer than partial_: no event line
};

/**
 * Reads the queue events of this process on one GPU from the driver's event stream
 * (AMDKFD_IOC_SMI_EVENTS). An eviction stops every queue of the process on every GPU it uses until
 * the driver restores them, and work on the cards stands still meanwhile. The driver reports one
 * event per GPU for each such stop, so the counters of two GPUs of one process count the same
 * stops.
 *
 * The driver delivers the events of processes whose PID, as each sees its own, is this process's,
 * and with CAP_SYS_ADMIN those of every process; only lines with this process's PID are used. A
 * process of another PID namespace that has the same PID there and uses the same GPU is therefore
 * read as this one: its stops are counted and noted, too. This process ends only on a suspend
 * eviction that is never restored (kfd_suspend_lost), and the driver suspends and restores every
 * process of the host together, so such a process can end this one only when the driver fails to
 * restore that process alone after a suspend, and only while this process is idle (a round's
 * progress excludes it). The driver keeps 8 KiB of unread
 * events and drops any that do not fit, so the counts are lower bounds when hundreds of events
 * fall between two reads (KfdQueueEvents::read).
 *
 * Construction never throws: without the device, the driver or the subscription the counts are
 * absent and no stop is reported. Every call first reads the events that have arrived, without
 * waiting for any, and writes a line to stderr for each stop that is long enough to explain a
 * stall (KfdQueueStopNotice). Calls may come from any thread; one mutex serializes them, held for
 * those reads and lines only.
 */
class KfdQueueEvictions {
public:
    // `pci` is the GPU's normalized domain:bus:device.function (normalize_helper_pci).
    explicit KfdQueueEvictions(std::string_view pci) noexcept;
    ~KfdQueueEvictions();

    KfdQueueEvictions(const KfdQueueEvictions&)            = delete;
    KfdQueueEvictions& operator=(const KfdQueueEvictions&) = delete;

    // Evictions since construction, or nothing when the driver's events cannot be read.
    [[nodiscard]] std::optional<KfdQueueEvictionCounts> count() noexcept;
    // The stop that lasts at `now`; nothing while the queues run or when the events cannot be
    // read.
    [[nodiscard]] std::optional<KfdQueueStop>
    stop(std::chrono::steady_clock::time_point now) noexcept;
    // False when the driver's events cannot be read, so that stop() never reports one.
    [[nodiscard]] bool readable() noexcept;
private:
    void close_stream() noexcept;
    // Gives every arrived event to events_ and writes the notices that are due; false, with the
    // stream closed, when it ended.
    [[nodiscard]] bool read_events(std::chrono::steady_clock::time_point now) noexcept;

    std::mutex mutex_;
    int stream_ = -1; // the event stream of the GPU, or -1
    KfdQueueEvents events_;
    std::string pci_; // of the GPU, for the notices
};

} // namespace ninfer
