# Flash-Next decode mailbox: one publication word and a lean request publisher

Branch `flash-next-mailbox-word` from `qwen3.8-flash-next` `678165f73`. Inputs:

- the R9700 C4 study, `out/sol/gpu-train/r9700-c4/report.md` (lever "header in poll load");
- the correctness review `out/sol/gpu-train/mailbox-header/review-correctness.md`;
- the alternatives review `.../review-alternatives.md`;
- the round-trip probe `.../probe/`.

The wire version and field widths below describe the original v4 change, not the current
protocol. See [the expert-helper reference](../docs/maintainer/qwen3.8-flash-next-expert-helper.md)
for the current wire.

## 1. Decision

One wire revision (`kExpertWireVersion` 4) makes three changes to the decode slots:

1. **Publication word.** A decode slot header is a single 64-bit word. It packs the round sequence
   with the layer, status, packet columns and compact count N. One aligned 64-bit system-scope
   release store publishes it. A consumer's matching poll load therefore returns everything it
   checks: it issues the acquire fence and goes straight to the payload. This removes one dependent
   mapped round trip per packet on the R9700 (request import) and one on the 5090 (response
   acquire).
2. **Lean request publisher.**
   - The writer-guard handshake runs only on the request-DMA route (packet columns ≥
     `kExpertMailboxDmaTokens`); it is the only route whose fixed DMA nodes can read a slot without
     a matching publication.
   - The publisher issues no drain-flag loads.
   - It reads the ingress line at entry, overlapped with the payload copy, and validates the packet
     at publish time.
   - Together these remove about 3-4.5 µs of dependent round trips and fences from every
     mapped-route packet on the 5090 stream.
3. **Ingress hoist on both sides.** The control-line loads and the first poll's loads are issued
   together.
   - The ISA of `678165f73` showed them serialized in the R9700 import: the leader's `global_load_b128`
     of the control line was followed by `s_wait_loadcnt 0`, because the compiler completes every
     load live into a loop and the packet width branched on the loaded values. The observer CTAs
     serialized them the same way through scalar loads.
   - The SASS showed the same on the 5090: the acquire branched on the ingress values before
     polling, and the publisher branched on them before its copy.
   - The fix peels the first poll and derives the packet width only after a match or at
     publication.
   - The checked ISA/SASS now shows the control and first-poll loads issued back to back, with one
     wait (import leader and observers, acquire), and the publisher's ingress loads outstanding
     across its copy.
   - What remains before the first poll is the dependent kernarg pointer load.

Out of scope:

- The prefill DMA ring is unchanged (§6).
- Import overlap on a second HIP stream is a separate follow-up.
- A8 decode request rows were rejected by the user.

Numerics are unchanged, so outputs must be bit-identical.

## 2. Measured round trips (probe, 2026-11-24)

The probe runs 64 dependent loads per kernel over a pointer chain in the mailbox's own kind of
memory, with 100 trials:

- CUDA: `cudaHostAlloc(Mapped|Portable)`, `ld.relaxed.sys`, `%globaltimer`.
- HIP: `hipHostRegister(Mapped)`, system-scope relaxed `__hip_atomic_load`, `wall_clock64`.

| device | idle chain | idle pair (plain + atomic, independent) | beside a 64 MB H2D copy loop on the same device |
|---|---|---|---|
| RTX 5090, r | 0.625 µs (p90 0.644) | 0.631 µs | 3.2 µs (p90 3.7) |
| R9700, R | 1.913 µs (p90 1.970) | 1.968 µs | 14.5 µs (p90 14.5) |

- **Pair overlap.** An independent plain load and a relaxed system load issued together cost one
  round trip on both devices. Whether the real import kernel does the same is decided by its ISA,
  not by this probe (§9).
- **Ready-packet import wait.** It is 6.0-6.2 µs (C12 B ring) against R = 1.9 µs. The import
  therefore pays about three serialized round trips before its first match, or it contends with
  the Op's response writes. The `import_start → import_acquired` stamps of the new build attribute
  this.
- **Bulk-copy contention.** Bulk copies on the same link (movement-stage bank copies, mirror
  readbacks, request DMA) inflate a mapped round trip about 5× on the 5090 and 7.5× on the R9700.
  Every dependent round trip removed is therefore worth more in rounds that overlap a copy.

## 3. Current protocol (head `678165f73`)

### Layout

- `ExpertWireHeader` (`expert_mailbox_protocol.h:75-85`) is `alignas(128)`: `u64 sequence`, then
  `u32 version, layer, tokens, compact_tokens, status`, then `u64 copy_guard` at offset 32.
- Each decode slot is laid out as request header (+0), response header (+128), then the
  activation, id, weight and partial planes (`expert_mailbox.cpp`, `view_at`).
- The region is `cudaHostAlloc(Mapped|Portable)` (`expert_mailbox.cpp:156`), registered with HIP
  through `hipHostRegister(Mapped)` (`hip_device.cpp:172`).

### Request publisher (`expert_mailbox.cu:53-69`, `expert_mailbox.cuh:89-135`)

The dependent mapped operations, in order:

1. the ingress load;
2. the writer guard: `seq_cst` store, `__threadfence_system`, seal `seq_cst` load, then
   `cancelled()`;
3. the payload copy, `__threadfence_system` and the barrier;
4. `cancelled()` again;
5. the plain field stores;
6. the release store of the sequence;
7. the release store of `copy_guard = 0`.

The kernel takes 6.0 / 6.9 / 7.3 µs at C1 / C4 / C8 (nsys, `e036ee61`). `prefill_publish`, which
is one fence, one round trip and a release, takes 2.4 µs.

### Request import (`expert_mailbox.hip:180-298`)

CTA 0 runs `acquire_request`; every other CTA runs `observe_request`.

1. Plain ingress loads (`:186-188`).
2. Per poll: the relaxed sequence plus the cancellation line and both failure codes (`:192-193`),
   one round trip.
3. On a match: the fence, then the fields (`request_compact`, `:155-166`), **one dependent round
   trip**.
4. The payload: rows and route planes depend on N (`:288-297`).

CTA 0 then stores the response header fields (`:234-241`) and stages `*publication = sequence`
(`:242`). The Op (`moe_helper_experts.hip:1004-1008`, `:1215-1216`) or `publish_packet`
(`expert_mailbox.hip:321-326`) release-stores that value into the response sequence.

### Response acquire (`expert_mailbox.cu:78-108`, `expert_mailbox.cuh:140-219`)

1. Ingress.
2. Polls.
3. On a match: the fence, then `cancelled()` and `response_matches` (`.cuh:192-193`),
   **one dependent round trip**.
4. The payload.

## 4. Wire format

```c++
enum class ExpertDecodeStatus : std::uint32_t { Work = 1, Skip = 2, Failed = 3 };
struct alignas(128) ExpertDecodeHeader {
    std::uint64_t word;       // publication word (below); one writer
    std::uint64_t copy_guard; // request: CUDA writer-active sequence (DMA route only);
                              // response: HIP seal sequence (DMA route only)
};
```

`copy_guard` moves from offset 32 to offset 8. Every user names the field, so nothing else changes.

| bits | field | range |
|---|---|---|
| 63..22 | round sequence | < 2^42 |
| 21..16 | layer | < 48 |
| 15..14 | status | Work 1, Skip 2, Failed 3; raw 0 is invalid |
| 13..7 | packet columns | ≤ 96 |
| 6..0 | compact count N | ≤ columns |

The codec (`expert_mailbox_protocol.h`, `NINFER_WIRE_HOST_DEVICE constexpr`):

- `expert_decode_word(sequence, layer, status, columns, compact)` masks every field to its width,
  so an out-of-range value never bleeds into another field.
- The extractors return raw values, and `expert_decode_status_valid` rejects raw 0.
- A Failed word carries columns 0 and N 0. Its consumers read only the sequence, the layer and the
  status.
- `kExpertSequenceLimit = 2^42` replaces the 2^44 bound. `start_round` throws when
  `sequence + 1 >= 2^42`, so the last sequence used is 2^42 − 1 (the review's off-by-one, LOW-2).
  Sequences start at 2^32, leaving 4.4·10^12 rounds.
- The prefill ring keeps `ExpertWireHeader` and its 64-bit tickets. `ExpertWireStatus` loses
  `Skip`, which only decode used.

Stale words cannot match. Every word carries a sequence that is unique per round. Rings without a
packet in a round launch no consumer. `begin` admits one active round. Zero-initialized memory
never matches a sequence ≥ 2^32 + 1.

## 5. Atomicity: what the design newly depends on

- **Today.** Nothing depends on 8-byte single-copy atomicity in practice:
  - the decode sequence's high half stays 1 for 2^32 rounds, so any 32-bit mix of the previous
    and current value is one of the two;
  - header fields are reread after the fence;
  - `qualify_expert_mailbox` exchanges non-racing values and proves only that a value crosses
    intact once it has landed.
- **The new dependency.** The word's low half holds sequence bits 9..0 and the fields; its high
  half holds sequence bits 41..10. A tear that pairs a new high half with an old low half matches
  whenever the slot's previous publication is congruent to the current sequence modulo 1024. That
  is routine: split-ring slots idle through unsplit rounds, and prefill rounds consume sequences.
  The reader would then accept old fields silently. **The design newly depends on 8-byte
  single-copy atomicity for racing reads across both links.**
- **Why it is expected to hold.**
  - An aligned 8-byte `st/ld.*.sys.u64` (CUDA) or `global_{load,store}_b64 scope:SCOPE_SYS` (gfx12)
    is a single TLP of at most 2 DW. Switches do not split it.
  - It cannot cross a read completion boundary.
  - The x86 root complex commits it within one 64-byte cache line.
  - PTX makes scalar 64-bit morally strong accesses single-copy atomic. Vector accesses get no such
    guarantee, so the word is never written as part of a vector.
  - PCIe itself leaves racing-read granularity outside its scope, apart from a recommendation for
    aligned DW/QW. So this is a hardware argument, not a specification guarantee.
- **The licence.** The torn-word fuzz (§9, step 4) is this design's qualification and the gate
  before any other GPU step: a single tear stops the work. The startup nonce exchange stays as it
  is; it is not an atomicity qualification.
- **Rejected alternatives:**
  - Loading the old fields optimistically with the sequence: stale fields can be self-consistent.
  - A sequence in every 8-byte word, or a per-line checksum: extra loads to carry about 22 bits
    that fit in the polled word.
  - 16- or 128-byte atomicity: neither PTX vectors nor PCIe provide it.

## 6. Protocol after the change

### Request publisher (CUDA; `expert_mailbox_cuda_publish` gains the packet's `tokens`, fixed per captured graph)

**Mapped route (tokens < 48), all 256 threads:**

1. The leader issues the ingress loads at entry.
2. Every thread copies `min(*count, tokens)` rows and the two route planes. The ingress latency
   overlaps the VRAM loads and the posted stores.
3. `__threadfence_system`, then the barrier.
4. The leader validates and publishes, in this order:
   - it validates `count ≤ tokens`, `ingress packet == tokens` and `tokens ≤ capacity`;
   - on failure it records Protocol first, then publishes a Failed word;
   - otherwise it release-stores `word(seq, layer, Work or Skip, tokens, count)`.

There is no writer guard, no drain load and no `copy_guard` store.

**DMA route (tokens ≥ 48):** as today: ingress, guard handshake, copy, publish, guard clear. The
handshake drops its `cancelled()` term. Only the seal decides writability: an unsealed slot may
be written in a cancelled round, because nothing licenses it and HIP's seal joins the writer.

**What Failed now means.** A Failed request word now means only that CUDA saw an invalid packet,
and it has already recorded Protocol on its own line, release-ordered before the word.
Cancellation never produces a request word.

- On the mapped route, a late writer after a HIP deadline or cancel writes bytes that nothing
  reads: HIP reads payload only after a matching publication, and the slot is reused only after
  both runtimes join.
- `seal-timeout` keeps its meaning at T ≥ 48.

### Request import (HIP)

**Before the loop:** the leader loads the ingress line and the first poll (word plus drain flags)
together; compares follow all loads.

**Each poll:** a stop flag in the same iteration drains, as today, and is checked before
classification. A match is `word >> 22 == sequence`. The matched value is then classified with no
further load:

- **Failed:** the leader records Cancelled. This is benign: CUDA's Protocol record, visible after
  the fence, makes `fail` a no-op. The count stays 0, and the response is staged Failed.
- **Field mismatch** (layer, columns ≠ graph tokens or ingress packet, N > columns, a status that
  disagrees with N, or raw status 0): Protocol.
- **Otherwise:** the system acquire fence, then the payload with this N.

**Observer CTAs:** they run the same classification without recording anything, and return 0 for
anything but Work or Skip.

**Seal:** the seal store and the guard wait after a failed import run only at tokens ≥ 48, where
DMA nodes follow.

**Response staging:** the response field stores are removed. The import stages
`*publication = word(sequence, layer, status, tokens, compact)`; a Failed response carries
columns 0 and N 0. The Op and `publish_packet` store that value unchanged: **no Op change**.

### Response acquire (CUDA)

A match is `word >> 22 == round.sequence`. The rules, in order:

1. A drain flag loaded in the matching iteration: Cancelled, no payload. The `late-cancel` test
   keeps its "no output byte written" result, because the host's cancel precedes the launch.
2. A Failed word: Cancelled. HIP staged Failed only after its own `fail(...)`, which its release
   orders before the word. Its record carries the cause, and a fatal one keeps `fail(Cancelled)`
   a no-op.
3. A field mismatch: Protocol.
4. Otherwise: the fence, then the payload.

The post-match `cancelled()` reload and `response_matches` are removed. On the response side that
reload was a correct mechanism, not luck: HIP's record is always ordered before a Failed word, and
the reload ran after the fence. The word's status carries the same information without a load. A
host cancel or abort that races the matching poll may let a Work payload be copied. `finish()`
never licenses that round: a host cancellation of this sequence yields Host Cancelled, and an
abort carries a Host Deadline or Runtime record.

### What this fixes

At `678165f73`, HIP could read a request published Failed by a cancellation together with a stale
cancellation line (two independent PCIe reads). It would then latch Protocol, a fatal code, and a
benign cancel would poison the helper. The race needs non-posted read reordering of at least one
CUDA round trip and has never been observed, but the memory model allows it. In the new protocol
cancellation never produces a Failed word, and a Failed word classifies as Cancelled.

### Unchanged

- The host watchdog compares `word >> 22`; a Failed response still completes the round.
- `abort_round`, `cancel_and_drain`, `recover_host_cancel`, sticky fatal records, the abort and
  cancellation lines, and the rule that flags are never reset.
- The prefill ring: one round trip is under 0.1% of a millisecond-scale request.
- Movement-stage bank copies, `write_bank_entry` and mirror readbacks run on their own streams at
  settled boundaries. They share only the links, whose contention §2 quantifies.
- **CUDA graph capture.** Publish and acquire stay captured in the decode graphs
  (`forward.cpp:2004`, `:2143`). Publish takes the chunk's packet columns, which are fixed per
  graph shape, as a kernel argument. The word is computed on the device at replay. No host
  per-round update and no new node.
- The HIP round graphs keep their nodes; the staged `publication` changes meaning, not address.

### Joined host reader

`ExpertHelper` round timing (`expert_helper.cpp:1030-1043`) decodes N and the columns from the
request word. It also requires the round's sequence and a Work or Skip status: `begin_round`
stores the sequence. Anything else marks the round's headers invalid.

## 7. Expected saving

Inputs:

- r = 0.63 µs and R = 1.9 µs, idle (§2).
- The publisher trim saves about 3-4.5 µs per mapped packet, from the measured kernel times
  6.0-7.3 µs against a remaining fence, copy and release of about 2.5-3.5 µs.
- The 5090 saving is serial stream time and always counts. The R9700 saving counts in layers
  where the 5090 waits for that packet.

| cell | packets/layer | publisher trim | word: 5090 | word: R9700 | total / round | round | share |
|---|---|---|---|---|---|---|---|
| C1 K5 (T6) | 1 | 0.14-0.22 ms | 0.03 ms | ≤ 0.09 ms | 0.17-0.34 ms | ~12 ms | 1.4-2.8% |
| C4 K5 (T24) | 1 | 0.14-0.22 ms | 0.03 ms | 0.09 ms | 0.26-0.34 ms | ~19.6 ms | 1.3-1.7% |
| C8 K3-K5 (split) | 2 | 0.29-0.43 ms | 0.06 ms | ≤ 0.09-0.18 ms | 0.35-0.67 ms | 22.8-27.0 ms | 1.5-2.5% |
| C12 K2-K3 (split) | 2 | 0.29-0.43 ms | 0.06 ms | ≤ 0.09-0.18 ms | 0.35-0.67 ms | ~30 ms | 1.2-2.2% |
| C12 T > 48 (DMA route) | 1 | 0 (guarded) | 0.03 ms | 0.09 ms | ≤ 0.12 ms | — | ≤ 0.4% |

In rounds that overlap link-bound copies, each removed round trip is worth up to 5-7.5× more.

## 8. Follow-ups, not in this change

- **Import overlap with the preceding Op on a second HIP stream** (C12 split rounds, 0.5-1.0 ms).
- **Kernarg placement on the R9700** (`HIP_FORCE_DEV_KERNARG`), an A/B with no code change.
- **Staggered polling on the R9700**, about 0.05-0.1 ms at C1/C4.
- **Early activations** at C1/C4, re-screened with an unguarded writer. That is now possible
  because the mapped route has no writer guard.
- **Push into R9700 VRAM.** Not available: no NVIDIA→AMD P2P. A CPU relay into the BAR nets about
  4 µs/packet against a dedicated spinning core, so it is not recommended.

## 9. Change set and verification

Change set:

- `src/core/expert_mailbox_protocol.h`: the codec, `ExpertDecodeHeader`, `ExpertDecodeStatus`,
  the sequence limit, version 4.
- `src/core/expert_mailbox.{cuh,cu,hip,cpp,h}`: the publisher, import and acquire as in §6, the
  watchdog, the bound, the `tokens` argument to publish.
- `src/targets/qwen3_8_flash_next/impl/runtime/forward.cpp`: publish takes the packet's tokens.
- `src/targets/qwen3_8_flash_next/impl/runtime/expert_helper.{cpp,hip}`: the response word
  pointer and the joined reader.
- `tests/test_expert_mailbox*.{cpp,cu,hip}`: the signal flag moves to `->word`, and the new cases
  below.
- A CPU codec test.
- Helper doc: decode-slot headers, publish/acquire ordering, the post-acquire drain text, the
  writer guard.

Verification, in order:

1. **CPU:** the codec test, covering:
   - exact pack/unpack over field boundaries;
   - masking of out-of-range N, columns and layer (count ≥ 128);
   - the status-0 reject;
   - the 2^42 boundary.

   Also clang-tidy `--changed`, and the `-Werror` dual build (`-j 8`, `nice 10`, under the build
   lock).
2. **ISA/SASS (no GPU):**
   - `import_packet` must have no mapped load between the match and the payload loads, and its
     control loads must be issued with the first poll, with no wait between them.
   - The `acquire` SASS must show the same.
   - The mapped-route `publish` must issue the ingress loads before the copy loop.
3. **Independent code review** (coordinator) before any GPU use.
4. **Gate: torn-word fuzz** (`ninfer_expert_mailbox_test word-atomicity`, about 60 s per
   direction):
   - *Writer.* It republishes one slot's word with a release store, stepping the sequence by 1025
     (so both 32-bit halves change on every write) and setting the fields to a fixed hash of the
     sequence.
   - *Reader.* It polls on the other device and counts any value that fails one of these checks:
     - the sequence lies on the writer's lattice;
     - the fields equal the hash of the sequence;
     - the sequence never decreases.
   - *Directions.* CUDA→HIP and HIP→CUDA, each beside a 64 MB copy loop on both links.
   - *Criterion.* Zero tears. Any tear stops the work.
5. **Mailbox suite** under `guard.sh`'s `guarded`:
   - The full default run. `seal-timeout` runs at T48/T96 only; at T1/T20 there is no guard.
   - The separate CTests (`prefill-stall`, `prefill-hip-stall`, `prefill-cuda-fault`,
     `async-error`, `late-finish`, `split`, `host-exception-reuse`).
   - New cases:
     - **stale words:** previous-round words seeded through the host alias at idle, in every
       primary and split slot, with different N, columns, status and layer and a sequence of the
       current one minus k·1024. Then a normal unsplit round, followed by a split round.
     - **Failed request word:** the existing `invalid` mode (CUDA publishes an invalid packet).
       It now also asserts that the joined failure is CUDA's Protocol record, and that HIP adds
       no Protocol record of its own. Cancellation no longer produces request words, so no
       cancel variant exists.
     - **Failed response word, with host cancel:** a Failed response word of this round seeded
       through the host alias with no HIP record visible (the stricter case), so the acquire's
       poll sees neither a record nor a drain flag, then `box.cancel()`. Expected: a Cancelled
       record with this round's sequence, no payload copy, a successful `cancel_and_drain`, and a
       successful `begin`.
     - **The same without a host cancel:** the mailbox refuses reuse, and no Protocol record is
       written.
     - **Late writer at T20 after a HIP deadline:** licenses nothing.
6. **compute-sanitizer** memcheck and racecheck on `delayed 20` and `late-cancel 20`. Racecheck
   covers the shared `valid` and `n` broadcasts only.
7. **Helper Engine suite:** `ninfer_flash_next_helper_graph_test` and
   `ninfer_qwen3_8_flash_next_engine_real_test` with the helper. The helper-off suite is skipped:
   the code compiles only with the helper.
8. **Decode-forced identity:** base against candidate at C1 K5, C4 K5, C8 K3 (split) and C12 K7
   (DMA route), each from a fresh start, since mirrors depend on earlier traffic. The criterion is
   bit-identical tokens and logits.
9. **Speed:** fixed-work `lanes-time`, two alternating base/candidate pairs at C1 K5, C4 K5,
   C8 K3 and C12 K3. Attribute the saving with the stamps:
   - CUDA `publish_end` relative to kernel start;
   - HIP `import_start → import_acquired` and its end;
   - CUDA `acquire_end`.

   GPU budget: about 1-1.5 h.
