#pragma once

#include "generation_service.h"

namespace ninfer::serve {

// Maps Engine publications to a protocol-neutral stream and final outcome. The stream
// sink and any state borrowed by the token resolver must outlive this handoff.
class GenerationOutputHandoff final : public ninfer::OutputSink {
public:
    using TokenBytes = std::function<std::string(ninfer::TokenId)>;

    GenerationOutputHandoff(TokenBytes token_bytes, const StreamSink* sink,
                            std::uint64_t request_id,
                            std::function<void(const ninfer::RecoveryEvent&)> on_recovery,
                            ReasoningLogprobs reasoning_logprobs);

    void recovery_event(const ninfer::RecoveryEvent& event) override;
    void publish(ninfer::OutputDelta delta) override;
    void finish_logprobs(const ninfer::GenerationResult& result, GenerationOutcome& outcome) const;

    [[nodiscard]] std::size_t content_bytes() const noexcept { return content_bytes_; }

private:
    TokenBytes token_bytes_;
    const StreamSink* sink_;
    std::uint64_t request_id_;
    std::size_t content_bytes_ = 0;
    std::function<void(const ninfer::RecoveryEvent&)> on_recovery_;
    ReasoningLogprobs reasoning_logprobs_;
};

} // namespace ninfer::serve
