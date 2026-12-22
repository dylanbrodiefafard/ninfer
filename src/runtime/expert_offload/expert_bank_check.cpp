#include "runtime/expert_offload/expert_bank_check.h"

#include "core/expert_mailbox.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::runtime::expert_offload {
namespace {
constexpr std::chrono::seconds kPartDeadline{30};
} // namespace

ExpertBankCheck::ExpertBankCheck(std::span<const std::byte> bank, const HipStream& stream,
                                 std::vector<ExpertBankPart> parts)
    : bank_(bank), stream_(stream), parts_(std::move(parts)),
      device_result_(std::make_unique<HipBuffer>(sizeof(std::uint64_t))),
      host_result_(std::make_unique<HipPinnedBuffer>(sizeof(std::uint64_t))) {
    if (parts_.empty()) { throw std::invalid_argument("expert bank check: no resident part"); }
    for (const ExpertBankPart& part : parts_) {
        if (part.offset > bank_.size() || part.bytes > bank_.size() - part.offset) {
            throw std::invalid_argument("expert bank check: a part lies outside the bank");
        }
    }
}

ExpertBankCheck::~ExpertBankCheck() {
    if (queued_ == nullptr) { return; }
    try {
        done_.synchronize();
    } catch (const std::exception& error) {
        [[maybe_unused]] auto* const device = device_result_.release();
        [[maybe_unused]] auto* const host   = host_result_.release();
        std::fprintf(stderr, "expert bank check retains its result buffers: %s\n", error.what());
    }
}

void ExpertBankCheck::queue(const ExpertBankPart& part) {
    // Mark the part first: even a failure to record the event leaves work the destructor must join.
    queued_   = &part;
    deadline_ = std::chrono::steady_clock::now() + kPartDeadline;
    expert_mailbox_hip_checksum(bank_.data() + part.offset, part.bytes,
                                static_cast<std::uint64_t*>(device_result_->data()), stream_);
    hip_copy_to_host(host_result_->data(), device_result_->data(), sizeof(std::uint64_t), stream_);
    done_.record(stream_);
}

bool ExpertBankCheck::result_matches(const ExpertBankPart& part) const noexcept {
    return *static_cast<const std::uint64_t*>(host_result_->data()) == part.checksum;
}

std::optional<ExpertBankCheck::Outcome> ExpertBankCheck::step() {
    std::optional<Outcome> outcome;
    if (queued_ != nullptr) {
        if (!done_.ready()) {
            if (std::chrono::steady_clock::now() >= deadline_) {
                throw HipError("expert bank check: record " + std::to_string(queued_->record) +
                               " was not read within " + std::to_string(kPartDeadline.count()) +
                               " s");
            }
            return std::nullopt;
        }
        const ExpertBankPart* const part = std::exchange(queued_, nullptr);
        outcome                          = Outcome{part, result_matches(*part)};
        if (!outcome->matches) { return outcome; }
    }
    queue(parts_[next_]);
    next_ = (next_ + 1) % parts_.size();
    return outcome;
}

bool ExpertBankCheck::matches_now(const ExpertBankPart& part) {
    if (queued_ != nullptr) { done_.synchronize(); }
    queue(part);
    done_.synchronize();
    queued_ = nullptr;
    return result_matches(part);
}

} // namespace ninfer::runtime::expert_offload
