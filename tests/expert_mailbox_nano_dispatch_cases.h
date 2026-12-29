// Included by test_expert_mailbox.cpp in its fixture namespace.

enum class NanoPacketCase : std::uint8_t { Both, First, Second, Empty, Count, Width, InverseTail };

constexpr std::int32_t kNanoRoutes      = 10;
constexpr std::int32_t kNanoHidden      = 768;
constexpr std::size_t kNanoXWords       = kNanoGeometry.activation_bytes / sizeof(std::uint32_t);
constexpr std::size_t kNanoYWords       = kNanoGeometry.result_bytes / sizeof(std::uint32_t);
constexpr std::uint32_t kNanoAnswerSeed = 19;
constexpr std::uint32_t kUntouched      = 0xcdcdcdcdU;
constexpr std::array<std::int32_t, 2> kSentExpert{31, 511};

enum class NanoReturnMode : std::uint8_t { Serial, Concurrent };

struct NanoReturnCase {
    NanoReturnMode mode = NanoReturnMode::Concurrent;
    std::array<std::chrono::milliseconds, 2> delay{};
    std::optional<std::size_t> malformed;
    std::optional<std::size_t> missing;
    ExpertPairedReceiveProbe probe;
};

struct NanoDispatchCard {
    const HipStream hip;
    const CudaBuffer mask, map, source, count, x, ids, weights, out, local, times, receive_state;
    HipBuffer hx, hi, hw, live, done;
    ExpertMailbox box;
    ExpertMailboxView view;
    std::uint64_t sequence = 0;

    explicit NanoDispatchCard(std::uint32_t width, const ExpertMailboxGeometry& geometry)
        : mask(64), map(sizeof(std::int32_t) * width), source(sizeof(std::int32_t) * width),
          count(4), x(std::size_t{width} * geometry.activation_bytes),
          ids(std::size_t{width} * expert_route_plane_bytes(geometry)),
          weights(std::size_t{width} * expert_route_plane_bytes(geometry)),
          out(std::size_t{width} * geometry.result_bytes), local(64),
          times(sizeof(ExpertCudaRoundTimes)),
          receive_state(std::size_t{geometry.layers} * sizeof(ExpertCudaReceiveState)),
          hx(std::size_t{width} * geometry.activation_bytes),
          hi(std::size_t{width} * expert_route_plane_bytes(geometry)),
          hw(std::size_t{width} * expert_route_plane_bytes(geometry)), live(4), done(8),
          box(geometry, width, 0, {}, ExpertImportRoute::Mapped, std::chrono::seconds(150)),
          view(box.cuda_view(ExpertDecodeRing::Primary)) {}

    [[nodiscard]] ops::MoePairedPartitionPanel panel(std::int32_t columns) const {
        return {.elsewhere = Tensor(mask.data, DType::I32, {16}),
                .map       = Tensor(map.data, DType::I32, {columns}),
                .count     = Tensor(count.data, DType::I32, {1}),
                .source    = Tensor(source.data, DType::I32, {columns}),
                .ids       = Tensor(ids.data, DType::I32, {kNanoRoutes, columns}),
                .weights   = Tensor(weights.data, DType::FP32, {kNanoRoutes, columns})};
    }
};

// Both real cards import and answer in either arm. Check the words (with the current sequence),
// all active wire bytes and CUDA-acquired FP32 bits against a scalar oracle, then compare arms.
std::vector<std::uint32_t> nano_dispatch_packet(const std::array<const HipDevice*, 2>& devices,
                                                std::uint32_t width, NanoPacketCase test,
                                                ExpertHelperDispatch dispatch,
                                                std::optional<NanoReturnCase> returns = {}) {
    auto geometry   = kNanoGeometry;
    geometry.layers = 1;
    const CudaStream main, side;
    const ninfer::CudaEvent published(cudaEventDisableTiming), start(cudaEventDefault),
        end(cudaEventDefault);
    const bool concurrent   = returns && returns->mode == NanoReturnMode::Concurrent;
    const bool expired_tile = concurrent && returns->probe.hard_wait.count() != 0;
    const bool late_probe   = expired_tile && returns->probe.hold_point ==
                                                  ExpertPairedReceiveProbe::HoldPoint::AfterEntry;
    const bool join         = returns && !returns->missing && !returns->malformed && !expired_tile;
    const auto columns      = static_cast<std::int32_t>(width);
    const std::size_t x_bytes     = std::size_t{width} * geometry.activation_bytes;
    const std::size_t route_bytes = std::size_t{width} * expert_route_plane_bytes(geometry);
    const CudaBuffer x(x_bytes), ids(route_bytes), weights(route_bytes);
    const auto y_elems = std::size_t{width} * kNanoHidden;
    const CudaBuffer local_partial(y_elems * sizeof(float)), y(y_elems * sizeof(std::uint16_t)),
        norm(kNanoHidden * sizeof(std::uint16_t)),
        flags(ops::kMoeJoinMaxHelpers * sizeof(std::int32_t));
    std::vector<std::uint32_t> host_x(width * kNanoXWords);
    std::vector<std::int32_t> host_ids(std::size_t{width} * kNanoRoutes,
                                       2); // Expert 2 is a mirror.
    std::vector<std::uint32_t> host_weights(host_ids.size());
    for (std::size_t i = 0; i < host_x.size(); ++i) {
        host_x[i] = static_cast<std::uint32_t>(i) * 0x9e3779b9U;
    }
    for (std::uint32_t t = 0; t < width; ++t) {
        // Repeat the anchor's route pattern in three verification padding columns, but give
        // them distinct activation rows to detect an incorrect or lossy gather.
        const auto anchor = width == 48 && t >= 45 ? 0U : t;
        const auto j      = std::size_t{t} * kNanoRoutes;
        host_weights[j]   = 0x3f800000U;
        if ((test == NanoPacketCase::Both && anchor % 3 != 2) ||
            (test != NanoPacketCase::Both && test != NanoPacketCase::Second &&
             test != NanoPacketCase::Empty && t == 0)) {
            host_ids[j + 9]     = kSentExpert[0];
            host_weights[j + 9] = 0x80000000U; // An owned zero must survive with its sign bit.
        }
        if ((test == NanoPacketCase::Both && anchor % 3 != 1) ||
            (test == NanoPacketCase::Second && t == 0)) {
            host_ids[j + 3]     = kSentExpert[1];
            host_weights[j + 3] = 0x3e000001U;
        }
    }
    const auto upload = [](const CudaBuffer& dst, const auto& host) {
        cuda_check(cudaMemcpy(dst.data, host.data(), std::span(host).size_bytes(),
                              cudaMemcpyHostToDevice));
    };
    upload(x, host_x);
    upload(ids, host_ids);
    upload(weights, host_weights);
    if (join) {
        upload(norm, std::vector<std::uint16_t>(kNanoHidden, 0x3f80U));
        upload(local_partial, std::vector<float>(y_elems, 0.75F));
        cuda_check(cudaMemsetAsync(flags.data, 0, ops::kMoeJoinMaxHelpers * sizeof(std::int32_t),
                                   main.value));
    }
    const Tensor input(x.data, DType::BF16, {kNanoHidden, columns});
    const Tensor route_ids(ids.data, DType::I32, {kNanoRoutes, columns});
    const Tensor route_weights(weights.data, DType::FP32, {kNanoRoutes, columns});

    const auto make_card = [&](std::size_t h) {
        devices.at(h)->bind();
        return std::make_unique<NanoDispatchCard>(width, geometry);
    };
    std::array cards{make_card(0), make_card(1)};
    std::array panels{cards[0]->panel(columns), cards[1]->panel(columns)};
    ExpertMappedGather packets[2];
    for (std::size_t h = 0; h < cards.size(); ++h) {
        auto& card    = *cards.at(h);
        const auto& p = panels.at(h);
        packets[h] = {&card.view, static_cast<const std::int32_t*>(p.source.data),
                      static_cast<const std::uint32_t*>(p.count.data), p.ids.data, p.weights.data};
        std::array<std::uint32_t, ops::kMoeExpertMaskWords> elsewhere;
        elsewhere.fill(~0U);
        const auto owner = static_cast<std::uint32_t>(kSentExpert.at(h));
        elsewhere.at(owner / 32) &= ~(1U << (owner % 32));
        upload(card.mask, elsewhere);
        cuda_check(cudaMemsetAsync(card.out.data, 0xcd, std::size_t{width} * geometry.result_bytes,
                                   main.value));
        if (concurrent) {
            card.view.cuda_receive_state =
                static_cast<ExpertCudaReceiveState*>(card.receive_state.data);
        }
        if (dispatch == ExpertHelperDispatch::Paired || returns) {
            cuda_check(
                cudaMemsetAsync(card.times.data, 0, sizeof(ExpertCudaRoundTimes), main.value));
            card.view.cuda_times = static_cast<ExpertCudaRoundTimes*>(card.times.data);
        }
        const auto& slot = card.box.host_view(ExpertDecodeRing::Primary).slots[0];
        std::memset(slot.activations, 0xcd, x_bytes);
        std::memset(slot.ids, 0xcd, route_bytes);
        std::memset(slot.weights, 0xcd, route_bytes);
    }
    cuda_check(cudaDeviceSynchronize());
    for (std::size_t h = 0; h < cards.size(); ++h) {
        devices.at(h)->bind();
        auto& card      = *cards.at(h);
        const auto t    = h == 0 && test == NanoPacketCase::Width ? width - 1 : width;
        card.sequence   = card.box.begin(t, 0, main.value, card.hip, side.value);
        const auto view = card.box.hip_view(ExpertDecodeRing::Primary);
        if (!returns && h == 1) { mailbox_test_delay(card.hip); }
        auto* const live = static_cast<std::uint32_t*>(card.live.data());
        auto* const done = static_cast<std::uint64_t*>(card.done.data());
        expert_mailbox_hip_import(view, 0, card.hx.data(), nullptr, card.hi.data(), card.hw.data(),
                                  live, done, t, card.hip);
        if (returns && returns->delay.at(h).count() != 0) {
            mailbox_test_delay(card.hip, returns->delay.at(h));
        }
        if (!returns || returns->missing != h) {
            mailbox_test_nano_answer(card.hx.data(), card.hi.data(), card.hw.data(),
                                     view.slots[0].partial, live, kNanoAnswerSeed, card.hip, join);
            expert_mailbox_hip_publish(view, 0, done, t, card.hip);
        }
    }
    const std::uint32_t wrong_count = width + (test == NanoPacketCase::Count ? 1U : 0U);
    const auto corrupt_count        = [&](std::size_t h) {
        if (h == 0 && (test == NanoPacketCase::Count || test == NanoPacketCase::InverseTail)) {
            cuda_check(cudaMemcpyAsync(cards[0]->count.data, &wrong_count, sizeof(wrong_count),
                                       cudaMemcpyHostToDevice, side.value));
        }
    };
    if (dispatch == ExpertHelperDispatch::Paired) {
        ops::moe_expert_partition_paired(route_ids, route_weights, panels, side.value);
        corrupt_count(0);
        expert_mailbox_cuda_publish_paired(packets, 0, x.data, width, side.value);
    } else {
        for (std::size_t h = 0; h < cards.size(); ++h) {
            auto& p    = panels.at(h);
            auto& card = *cards.at(h);
            Tensor local(card.local.data, DType::I32, {16});
            Tensor staged(card.x.data, DType::BF16, {kNanoHidden, columns});
            ops::moe_expert_partition(input, route_ids, route_weights, p.elsewhere, nullptr, local,
                                      p.map, p.count, staged, p.ids, p.weights, side.value);
            corrupt_count(h);
            expert_mailbox_cuda_publish(card.view, 0, staged.data, nullptr, p.ids.data,
                                        p.weights.data, packets[h].count, width, side.value);
        }
    }
    cuda_check(cudaEventRecord(published.get(), side.value));
    cuda_check(cudaStreamWaitEvent(main.value, published.get(), 0));
    if (returns && !returns->missing &&
        std::ranges::all_of(returns->delay, [](auto delay) { return delay.count() == 0; })) {
        // Ready measurements isolate the complete receive, without HIP latency or host enqueue
        // between the start event and publication. Corrupt only the receive count, after HIP has
        // consumed the real packet and exported a valid response.
        for (const auto& card : cards) { card->hip.synchronize(); }
        if (returns->malformed) {
            const auto& card     = *cards.at(*returns->malformed);
            const auto oversized = width + 1;
            cuda_check(cudaMemcpyAsync(card.count.data, &oversized, sizeof(oversized),
                                       cudaMemcpyHostToDevice, main.value));
            cuda_check(cudaStreamSynchronize(main.value));
        }
    }
    if (returns) { cuda_check(cudaEventRecord(start.get(), main.value)); }
    if (concurrent) {
        const ExpertMappedReceive reads[2]{{&cards[0]->view, packets[0].count, cards[0]->out.data},
                                           {&cards[1]->view, packets[1].count, cards[1]->out.data}};
        expert_mailbox_cuda_acquire_paired(reads, 0, width, main.value, returns->probe);
    } else {
        for (std::size_t h = 0; h < cards.size(); ++h) {
            const auto& card = *cards.at(h);
            expert_mailbox_cuda_acquire(card.view, 0, packets[h].count, card.out.data, main.value);
        }
    }
    if (returns) { cuda_check(cudaEventRecord(end.get(), main.value)); }
    if (join) {
        const std::array partials{
            ops::MoeHelperPartial{Tensor(cards[0]->out.data, DType::FP32, {kNanoHidden, columns}),
                                  panels[0].map},
            ops::MoeHelperPartial{Tensor(cards[1]->out.data, DType::FP32, {kNanoHidden, columns}),
                                  panels[1].map}};
        Tensor out(y.data, DType::BF16, {kNanoHidden, columns});
        Tensor nonfinite(flags.data, DType::I32, {ops::kMoeJoinMaxHelpers});
        ops::moe_expert_join(Tensor(local_partial.data, DType::FP32, {kNanoHidden, columns}),
                             partials, Tensor(norm.data, DType::BF16, {kNanoHidden}), 1e-5F, out,
                             nonfinite, main.value);
    }
    const bool bad = test == NanoPacketCase::Count || test == NanoPacketCase::Width ||
                     test == NanoPacketCase::InverseTail;
    std::vector<std::uint32_t> results;
    std::array<ExpertCudaPacketTimes, 2> receive_times{};
    const auto untouched = [](const void* data, std::size_t words) {
        return std::ranges::all_of(std::span(static_cast<const std::uint32_t*>(data), words),
                                   [](auto word) { return word == kUntouched; });
    };
    for (std::size_t h = 0; h < cards.size(); ++h) {
        devices.at(h)->bind();
        auto& card           = *cards.at(h);
        const bool malformed = returns && returns->malformed == h;
        const bool missing   = returns && returns->missing == h;
        const bool late      = expired_tile && h == 0;
        const bool failed    = (h == 0 && bad) || malformed || missing || late;
        bool threw           = false;
        try {
            card.box.finish();
        } catch (const HipError&) { threw = true; }
        require(threw == failed, "unexpected mailbox settlement outcome");
        const auto& slot = card.box.host_view(ExpertDecodeRing::Primary).slots[0];
        std::vector<std::uint32_t> received(width * kNanoYWords);
        cuda_check(cudaMemcpy(received.data(), card.out.data, std::span(received).size_bytes(),
                              cudaMemcpyDeviceToHost));
        if (returns || dispatch == ExpertHelperDispatch::Paired) {
            ExpertCudaRoundTimes times{};
            cuda_check(cudaMemcpy(&times, card.times.data, sizeof(times), cudaMemcpyDeviceToHost));
            receive_times.at(h) = times.cuda[static_cast<std::size_t>(card.view.ring)][0];
        }
        if (late) {
            ExpertCudaReceiveState state{};
            cuda_check(
                cudaMemcpy(&state, card.receive_state.data, sizeof(state), cudaMemcpyDeviceToHost));
            const auto& stamp  = receive_times.at(h);
            const auto hard_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(returns->probe.hard_wait)
                    .count());
            const auto elapsed_ns = stamp.acquire_end - stamp.acquire_start;
            require(card.box.failure().code == ExpertWireError::Deadline &&
                        card.box.failure().side == ExpertWireSide::Cuda &&
                        state.verdict == ExpertCudaReceiveState::Verdict::Expired &&
                        slot.response->word == slot.request->word &&
                        untouched(received.data(), received.size()),
                    "a matching reply must not license a panel after hard expiry");
            if (late_probe) {
                require(expert_decode_compact(slot.response->word) == 1 && elapsed_ns > hard_ns &&
                            stamp.exposed_wait_ns == hard_ns,
                        "a match first observed past the cap must clamp the wait sample");
            } else {
                require(expert_decode_compact(slot.response->word) > 4 && elapsed_ns < hard_ns &&
                            stamp.exposed_wait_ns == 0,
                        "an on-time match must lose to a nonzero tile's expiry verdict");
            }
        } else if (malformed || missing) {
            require(card.box.failure().code ==
                            (malformed ? ExpertWireError::Protocol : ExpertWireError::Deadline) &&
                        card.box.failure().side == ExpertWireSide::Cuda &&
                        untouched(received.data(), received.size()),
                    "malformed or missing response must latch on CUDA without copying any tile");
        } else if (failed) {
            require(card.box.failure().code == ExpertWireError::Protocol &&
                        card.box.failure().side == ExpertWireSide::Hip &&
                        slot.request->word == expert_decode_word(card.sequence, 0,
                                                                 ExpertDecodeStatus::Failed, 0,
                                                                 0) &&
                        untouched(received.data(), received.size()),
                    "malformed request must publish Failed and license no output");
            if (dispatch == ExpertHelperDispatch::Paired) {
                require(untouched(slot.activations, width * kNanoXWords) &&
                            untouched(slot.ids, host_ids.size()) &&
                            untouched(slot.weights, host_weights.size()),
                        "gather touched mapped payload before rejecting a malformed request");
            }
        } else {
            if (dispatch == ExpertHelperDispatch::Paired) {
                const auto& stamp = receive_times.at(h);
                require(stamp.publish_end != 0 && stamp.publish_end <= stamp.acquire_start &&
                            stamp.acquire_start <= stamp.acquire_end,
                        "paired publish and acquire stamps must be set and ordered");
                if (h == 1 && returns && returns->delay[h] > std::chrono::seconds(20)) {
                    const auto waited = stamp.acquire_end - stamp.acquire_start;
                    require(concurrent ? waited > kExpertResponseWaitNs
                                       : waited < kExpertResponseWaitNs,
                            "helper 1 delay did not distinguish the concurrent and ordered timer "
                            "origins");
                }
            }
            const auto* packed_ids     = static_cast<const std::int32_t*>(slot.ids);
            const auto* packed_weights = static_cast<const std::uint32_t*>(slot.weights);
            std::vector<std::int32_t> map(width);
            cuda_check(cudaMemcpy(map.data(), card.map.data, std::span(map).size_bytes(),
                                  cudaMemcpyDeviceToHost));
            std::uint32_t row = 0;
            for (std::uint32_t t = 0; t < width; ++t) {
                const auto route_offset = std::size_t{t} * kNanoRoutes;
                const auto routes       = std::span(host_ids).subspan(route_offset, kNanoRoutes);
                if (std::ranges::find(routes, kSentExpert.at(h)) == routes.end()) {
                    require(map.at(t) == -1, "unrouted column names a compact result");
                    continue;
                }
                require(map.at(t) == static_cast<std::int32_t>(row),
                        "compact result map is not stable");
                require(std::memcmp(
                            static_cast<const std::uint32_t*>(slot.activations) + row * kNanoXWords,
                            host_x.data() + t * kNanoXWords, geometry.activation_bytes) == 0,
                        "compact activation bytes or row order differ from the oracle");
                std::array<std::int32_t, kNanoRoutes> expected_ids;
                std::array<std::uint32_t, kNanoRoutes> expected_weights;
                for (std::size_t j = 0; j < routes.size(); ++j) {
                    const bool owned    = routes[j] == kSentExpert.at(h);
                    expected_ids[j]     = owned ? routes[j] : ops::kMoeHelperInactiveExpert;
                    expected_weights[j] = owned ? host_weights[route_offset + j] : 0U;
                    const auto index    = std::size_t{row} * kNanoRoutes + j;
                    require(packed_ids[index] == expected_ids[j] &&
                                packed_weights[index] == expected_weights[j],
                            "compact metadata or slot order differ from the oracle");
                }
                for (std::size_t i = 0; i < kNanoYWords; ++i) {
                    const auto expected =
                        host_x[t * kNanoXWords + i % kNanoXWords] ^
                        static_cast<std::uint32_t>(expected_ids[i % kNanoRoutes]) ^
                        expected_weights[i / kNanoRoutes % kNanoRoutes] ^ (kNanoAnswerSeed << 20U) ^
                        static_cast<std::uint32_t>(i);
                    const auto bits = join ? (expected & 0x807fffffU) | 0x3f000000U : expected;
                    require(received[row * kNanoYWords + i] == bits,
                            "CUDA-acquired response differs from the deterministic HIP answer");
                }
                ++row;
            }
            require(slot.request->word == expert_decode_word(card.sequence, 0,
                                                             row == 0 ? ExpertDecodeStatus::Skip
                                                                      : ExpertDecodeStatus::Work,
                                                             width, row),
                    "compact header differs from the oracle");
            require(untouched(received.data() + row * kNanoYWords, (width - row) * kNanoYWords),
                    "acquire wrote past the populated prefix");
            results.insert(results.end(), received.begin(), received.end());
        }
    }
    if (join) {
        std::array<std::int32_t, ops::kMoeJoinMaxHelpers> nonfinite{};
        cuda_check(
            cudaMemcpy(nonfinite.data(), flags.data, sizeof(nonfinite), cudaMemcpyDeviceToHost));
        require(std::ranges::all_of(nonfinite, [](auto flag) { return flag == 0; }),
                "valid FP32 panels must not set a non-finite flag");
        std::vector<std::uint32_t> joined(y_elems / 2);
        cuda_check(cudaMemcpy(joined.data(), y.data, std::span(joined).size_bytes(),
                              cudaMemcpyDeviceToHost));
        results.insert(results.end(), joined.begin(), joined.end());
    }
    if (returns) {
        float ms = 0;
        cuda_check(cudaEventElapsedTime(&ms, start.get(), end.get()));
        if (returns->missing) {
            constexpr auto ns_per_ms = 1'000'000ULL;
            const auto limit_ms      = kExpertResponseWaitNs / ns_per_ms +
                                       (*returns->missing == 1 && test != NanoPacketCase::Second
                                            ? static_cast<std::uint64_t>(returns->delay[0].count())
                                            : 0U);
            require(ms >= static_cast<float>(limit_ms) - 100.0F &&
                        ms <= static_cast<float>(limit_ms) + 5000.0F,
                    "missing reply did not terminate within the device wait bound");
        }
        if (concurrent && join && returns->probe.hold_tile_zero.count() != 0) {
            constexpr float gate_us = 3.0F;
            const auto skew_ns      = static_cast<std::int64_t>(receive_times[0].acquire_start) -
                                      static_cast<std::int64_t>(receive_times[1].acquire_start);
            require(skew_ns >= 10'000'000, "helper 0's tile zero must enter after helper 1's");
            const float first_us  = static_cast<float>(receive_times[0].exposed_wait_ns) * 1e-3F;
            const float second_us = static_cast<float>(receive_times[1].exposed_wait_ns) * 1e-3F;
            const float wait_us   = reduce_expert_reply_wait_us(first_us, second_us, concurrent);
            if (returns->delay[0].count() != 0) {
                require(first_us > second_us && second_us > 5'000.0F && wait_us == first_us,
                        "the longer of two exposed waits must win without summing them");
            } else if (returns->delay[1].count() == 0) {
                require(wait_us < gate_us, "two ready replies must be below the mirror wait gate");
            } else {
                require(first_us < gate_us && wait_us > 5'000.0F && wait_us < 50'000.0F,
                        "the exposed wait must track the late reply, not the late CTA");
            }
        }
        std::printf(
            "mailbox Nano return W=%u mask=%u send=%s return=%s delay-ms=%lld/%lld "
            "receive-us=%.1f\n",
            width, static_cast<unsigned int>(test),
            dispatch == ExpertHelperDispatch::Paired ? "paired" : "serial",
            concurrent ? "concurrent" : "serial", static_cast<long long>(returns->delay[0].count()),
            static_cast<long long>(returns->delay[1].count()), static_cast<double>(ms) * 1000.0);
    }
    return results;
}

void nano_paired_dispatch(const HipDevice& first, const HipDevice& second) {
    const std::array devices{&first, &second};
    for (const auto width : {1U, 5U, 48U}) {
        for (const auto test : {NanoPacketCase::Both, NanoPacketCase::First, NanoPacketCase::Second,
                                NanoPacketCase::Empty}) {
            const auto serial =
                nano_dispatch_packet(devices, width, test, ExpertHelperDispatch::Serial);
            const auto paired =
                nano_dispatch_packet(devices, width, test, ExpertHelperDispatch::Paired);
            require(paired == serial, "paired and serial FP32 response bits differ");
        }
    }
    for (const auto test : {NanoPacketCase::Count, NanoPacketCase::Width}) {
        for (const auto dispatch : {ExpertHelperDispatch::Serial, ExpertHelperDispatch::Paired}) {
            static_cast<void>(nano_dispatch_packet(devices, 48, test, dispatch));
        }
    }
    static_cast<void>(nano_dispatch_packet(devices, 48, NanoPacketCase::InverseTail,
                                           ExpertHelperDispatch::Paired));
    std::puts(
        "mailbox Nano paired dispatch: exact packets and responses, malformed requests rejected");
}

void nano_returns(const HipDevice& first, const HipDevice& second, bool deadlines) {
    using namespace std::chrono_literals;
    const std::array devices{&first, &second};
    const auto compare = [&](std::uint32_t width, NanoPacketCase packets, ExpertHelperDispatch send,
                             std::array<std::chrono::milliseconds, 2> delay = {}) {
        const auto serial =
            nano_dispatch_packet(devices, width, packets, send,
                                 NanoReturnCase{.mode = NanoReturnMode::Serial, .delay = delay});
        const auto paired = nano_dispatch_packet(
            devices, width, packets, send,
            NanoReturnCase{.mode = NanoReturnMode::Concurrent, .delay = delay});
        require(serial == paired, "concurrent and ordered FP32 panels or flag-order join differ");
    };
    if (deadlines) {
        // Helper 1 exceeds 20 s after acquire entry, but not 20 s after the first ordered copy.
        compare(48, NanoPacketCase::Both, ExpertHelperDispatch::Paired, {10s, 23s});
        static_cast<void>(nano_dispatch_packet(devices, 48, NanoPacketCase::Both,
                                               ExpertHelperDispatch::Paired,
                                               NanoReturnCase{.missing = 0}));
        static_cast<void>(nano_dispatch_packet(devices, 48, NanoPacketCase::Both,
                                               ExpertHelperDispatch::Paired,
                                               NanoReturnCase{.delay = {3s, 0ms}, .missing = 1}));
        static_cast<void>(nano_dispatch_packet(devices, 48, NanoPacketCase::Second,
                                               ExpertHelperDispatch::Paired,
                                               NanoReturnCase{.missing = 1}));
    } else {
        // The nonzero tiles spend their entire short hard budget without a reply. Tile zero's
        // first probe, much later, sees the valid word but must lose to the expiry verdict.
        static_cast<void>(nano_dispatch_packet(
            devices, 48, NanoPacketCase::Both, ExpertHelperDispatch::Paired,
            NanoReturnCase{.delay = {500ms, 0ms},
                           .probe = {.hold_tile_zero = 1000ms, .hard_wait = 100ms}}));
        // No nonzero tile can latch expiry: helper 0's reply is ready but its only tile first
        // probes after its own cap. A match cannot bypass that cutoff.
        static_cast<void>(nano_dispatch_packet(
            devices, 1, NanoPacketCase::First, ExpertHelperDispatch::Paired,
            NanoReturnCase{
                .probe = {.hold_tile_zero = 200ms,
                          .hard_wait      = 50ms,
                          .hold_point     = ExpertPairedReceiveProbe::HoldPoint::AfterEntry}}));
        for (const auto delay : {0ms, 20ms}) {
            static_cast<void>(nano_dispatch_packet(
                devices, 48, NanoPacketCase::Both, ExpertHelperDispatch::Paired,
                NanoReturnCase{.delay = {0ms, delay}, .probe = {.hold_tile_zero = 100ms}}));
        }
        static_cast<void>(nano_dispatch_packet(
            devices, 48, NanoPacketCase::Both, ExpertHelperDispatch::Paired,
            NanoReturnCase{.delay = {250ms, 25ms}, .probe = {.hold_tile_zero = 100ms}}));
        for (const auto width : {4U, 16U, 32U, 34U, 48U}) {
            for (const auto packets : {NanoPacketCase::Both, NanoPacketCase::First,
                                       NanoPacketCase::Second, NanoPacketCase::Empty}) {
                compare(width, packets, ExpertHelperDispatch::Paired);
            }
        }
        for (const auto send : {ExpertHelperDispatch::Serial, ExpertHelperDispatch::Paired}) {
            compare(48, NanoPacketCase::Both, send, {20ms, 0ms});
            compare(48, NanoPacketCase::Both, send, {0ms, 20ms});
        }
        for (std::size_t h = 0; h < devices.size(); ++h) {
            static_cast<void>(nano_dispatch_packet(
                devices, 48, h == 0 ? NanoPacketCase::First : NanoPacketCase::Second,
                ExpertHelperDispatch::Paired, NanoReturnCase{.malformed = h}));
        }
    }
}

// Both preparation schedules reuse the same compact count/map/sum panels at every layer.
// Use the same two stream edges as Forward, with and without the host wait on mapped IDs.
void nano_routed_prepare(const HipDevice& first, const HipDevice& second) {
    using namespace std::chrono_literals;
    constexpr std::uint32_t width  = 48;
    constexpr std::uint32_t layers = 4;
    auto geometry                  = kNanoGeometry;
    geometry.layers                = layers;
    const std::array devices{&first, &second};
    constexpr auto route_elems  = std::size_t{width} * kNanoRoutes;
    constexpr auto route_bytes  = route_elems * sizeof(std::int32_t);
    constexpr auto panel_bytes  = std::size_t{width} * kNanoYWords * sizeof(float);
    constexpr auto joined_bytes = std::size_t{width} * kNanoHidden * sizeof(std::uint16_t);
    const auto replay           = [&](RoutedPrepare prepare, NanoReturnMode returns) {
        const CudaStream main, side;
        const ninfer::CudaEvent forked(cudaEventDisableTiming), routed(cudaEventDisableTiming);
        const CudaBuffer x(std::size_t{width} * kNanoXWords * sizeof(std::uint32_t)),
            ids(layers * route_bytes), weights(route_bytes), local(panel_bytes),
            norm(kNanoHidden * sizeof(std::uint16_t)), flags(ops::kMoeJoinMaxHelpers * sizeof(int)),
            joined(layers * joined_bytes), returned(layers * devices.size() * panel_bytes);
        const ninfer::PinnedHostBuffer readback(layers * route_bytes);
        std::vector<std::int32_t> host_ids(layers * route_elems, 2);
        // Successive layers exercise one, both and no participants and change the compact map.
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            for (std::uint32_t t = layer; t < width; t += layer + 1) {
                if (layer == 3) { break; }
                const auto i = std::size_t{layer} * route_elems + std::size_t{t} * kNanoRoutes;
                if (layer != 2) { host_ids[i] = kSentExpert[0]; }
                if (layer != 0 && t % 3 != 0) { host_ids[i + 1] = kSentExpert[1]; }
            }
        }
        cuda_check(
            cudaMemcpy(ids.data, host_ids.data(), layers * route_bytes, cudaMemcpyHostToDevice));
        cuda_check(
            cudaMemset(x.data, 0x3d, std::size_t{width} * kNanoXWords * sizeof(std::uint32_t)));
        cuda_check(cudaMemset(weights.data, 0, route_bytes));
        cuda_check(cudaMemset(local.data, 0, panel_bytes));
        const std::vector<std::uint16_t> host_norm(kNanoHidden, 0x3f80U);
        cuda_check(cudaMemcpy(norm.data, host_norm.data(), kNanoHidden * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice));
        cuda_check(cudaMemset(flags.data, 0, ops::kMoeJoinMaxHelpers * sizeof(int)));
        const auto make = [&](std::size_t h) {
            devices[h]->bind();
            auto card = std::make_unique<NanoDispatchCard>(width, geometry);
            std::array<std::uint32_t, ops::kMoeExpertMaskWords> elsewhere;
            elsewhere.fill(~0U);
            const auto expert = static_cast<std::uint32_t>(kSentExpert[h]);
            elsewhere[expert / 32] &= ~(std::uint32_t{1} << (expert % 32));
            cuda_check(cudaMemcpy(card->mask.data, elsewhere.data(), sizeof(elsewhere),
                                  cudaMemcpyHostToDevice));
            cuda_check(cudaMemset(card->out.data, 0xcd, panel_bytes));
            if (returns == NanoReturnMode::Concurrent) {
                card->view.cuda_receive_state =
                    static_cast<ExpertCudaReceiveState*>(card->receive_state.data);
            }
            return card;
        };
        const std::array cards{make(0), make(1)};
        // The nonblocking streams do not inherit the default stream's fixture initialization.
        cuda_check(cudaStreamSynchronize(nullptr));
        const std::array panels{cards[0]->panel(width), cards[1]->panel(width)};
        ExpertMappedGather sends[2];
        ExpertMappedReceive receives[2];
        std::array<ops::MoeHelperPartial, 2> partials;
        for (std::size_t h = 0; h < cards.size(); ++h) {
            devices[h]->bind();
            auto& card        = *cards[h];
            const auto& p     = panels[h];
            const auto* count = static_cast<const std::uint32_t*>(p.count.data);
            sends[h]          = {&card.view, static_cast<const std::int32_t*>(p.source.data), count,
                                 p.ids.data, p.weights.data};
            receives[h]       = {&card.view, count, card.out.data};
            partials[h]       = {Tensor(card.out.data, DType::FP32, {kNanoHidden, width}), p.map};
            static_cast<void>(card.box.begin(width, 0, main.value, card.hip, side.value));
            const auto view  = card.box.hip_view(ExpertDecodeRing::Primary);
            auto* const live = static_cast<std::uint32_t*>(card.live.data());
            auto* const done = static_cast<std::uint64_t*>(card.done.data());
            for (std::uint32_t layer = 0; layer < layers; ++layer) {
                expert_mailbox_hip_import(view, layer, card.hx.data(), nullptr, card.hi.data(),
                                          card.hw.data(), live, done, width, card.hip);
                if (layer % devices.size() == h) { mailbox_test_delay(card.hip, 10ms); }
                mailbox_test_nano_answer(card.hx.data(), card.hi.data(), card.hw.data(),
                                         view.slots[layer].partial, live, kNanoAnswerSeed + layer,
                                         card.hip, true);
                expert_mailbox_hip_publish(view, layer, done, width, card.hip);
            }
        }
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            cuda_check(cudaEventRecord(forked.get(), main.value));
            cuda_check(cudaStreamWaitEvent(side.value, forked.get(), 0));
            auto* const row = static_cast<std::byte*>(ids.data) + layer * route_bytes;
            ops::moe_expert_partition_paired(
                Tensor(row, DType::I32, {kNanoRoutes, width}),
                Tensor(weights.data, DType::FP32, {kNanoRoutes, width}), panels, side.value);
            expert_mailbox_cuda_publish_paired(sends, layer, x.data, width, side.value);
            copy_device_rows_async(static_cast<std::byte*>(readback.data()) + layer * route_bytes,
                                   route_bytes, row, route_bytes, route_bytes, 1, side.value);
            cuda_check(cudaEventRecord(routed.get(), side.value));
            cuda_check(cudaStreamWaitEvent(main.value, routed.get(), 0));
            if (prepare == RoutedPrepare::Host) {
                ninfer::targets::mistral5::wait_for_route_ids(routed.get(), nullptr);
            }
            if (returns == NanoReturnMode::Concurrent) {
                expert_mailbox_cuda_acquire_paired(receives, layer, width, main.value);
            } else {
                for (const auto& packet : receives) {
                    expert_mailbox_cuda_acquire(*packet.view, layer, packet.count, packet.partial,
                                                main.value);
                }
            }
            auto* const out = static_cast<std::byte*>(joined.data) + layer * joined_bytes;
            Tensor output(out, DType::BF16, {kNanoHidden, width});
            Tensor nonfinite(flags.data, DType::I32, {ops::kMoeJoinMaxHelpers});
            ops::moe_expert_join(Tensor(local.data, DType::FP32, {kNanoHidden, width}), partials,
                                 Tensor(norm.data, DType::BF16, {kNanoHidden}), 1e-5F, output,
                                 nonfinite, main.value);
            for (std::size_t h = 0; h < cards.size(); ++h) {
                auto* const saved = static_cast<std::byte*>(returned.data) +
                                    (layer * cards.size() + h) * panel_bytes;
                cuda_check(cudaMemcpyAsync(saved, cards[h]->out.data, panel_bytes,
                                           cudaMemcpyDeviceToDevice, main.value));
            }
        }
        for (std::size_t h = 0; h < cards.size(); ++h) {
            devices[h]->bind();
            cards[h]->box.finish();
        }
        require(std::memcmp(readback.data(), host_ids.data(), layers * route_bytes) == 0,
                "joined route readback differs from the original IDs");
        std::array<std::int32_t, ops::kMoeJoinMaxHelpers> nonfinite{};
        cuda_check(
            cudaMemcpy(nonfinite.data(), flags.data, sizeof(nonfinite), cudaMemcpyDeviceToHost));
        require(std::ranges::all_of(nonfinite, [](auto flag) { return flag == 0; }),
                "a valid reused FP32 panel produced a non-finite join");
        const auto return_bytes = layers * devices.size() * panel_bytes;
        std::vector<std::byte> result(return_bytes + layers * joined_bytes);
        cuda_check(cudaMemcpy(result.data(), returned.data, return_bytes, cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(result.data() + return_bytes, joined.data, layers * joined_bytes,
                              cudaMemcpyDeviceToHost));
        return result;
    };
    const auto expected = replay(RoutedPrepare::Host, NanoReturnMode::Serial);
    for (const auto returns : {NanoReturnMode::Serial, NanoReturnMode::Concurrent}) {
        require(replay(RoutedPrepare::Host, returns) == expected &&
                    replay(RoutedPrepare::Published, returns) == expected,
                "host and published schedules changed reused FP32 panels or BF16 join bytes");
    }
    std::puts("mailbox Nano routed prepare: exact reused panels and joins in both schedules");
}
