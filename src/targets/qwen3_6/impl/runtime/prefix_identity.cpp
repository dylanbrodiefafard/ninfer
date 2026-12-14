#include "targets/qwen3_6/impl/runtime/prefix_identity.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ninfer::targets::qwen3_6::detail {

namespace kv_tiers = ::ninfer::runtime::kv_tiers;

namespace {

constexpr std::uint64_t kFnvPrime64  = 1099511628211ULL;
constexpr std::uint64_t kFnvOffset64 = 14695981039346656037ULL;
constexpr std::uint64_t kChain1Xor   = 0xA5A5A5A5A5A5A5A5ULL;

void mix_u8(PrefixHash128& hash, std::uint8_t byte) {
    hash.lo = (hash.lo ^ static_cast<std::uint64_t>(byte)) * kFnvPrime64;
    hash.hi = (hash.hi ^ static_cast<std::uint64_t>(byte)) * kFnvPrime64;
}

void mix_bytes(PrefixHash128& hash, const void* data, std::size_t bytes) {
    const auto* raw = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) { mix_u8(hash, raw[i]); }
}

void mix_le32(PrefixHash128& hash, std::uint32_t value) {
    mix_u8(hash, static_cast<std::uint8_t>(value));
    mix_u8(hash, static_cast<std::uint8_t>(value >> 8));
    mix_u8(hash, static_cast<std::uint8_t>(value >> 16));
    mix_u8(hash, static_cast<std::uint8_t>(value >> 24));
}

void mix_le64(PrefixHash128& hash, std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
        mix_u8(hash, static_cast<std::uint8_t>(value >> shift));
    }
}

void mix_i32(PrefixHash128& hash, std::int32_t value) {
    mix_le32(hash, static_cast<std::uint32_t>(value));
}

void mix_f64(PrefixHash128& hash, double value) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    mix_le64(hash, bits);
}

void mix_token(PrefixHash128& hash, TokenId token, std::uint8_t type, std::int32_t p0,
               std::int32_t p1, std::int32_t p2) {
    mix_i32(hash, token);
    mix_u8(hash, type);
    mix_i32(hash, p0);
    mix_i32(hash, p1);
    mix_i32(hash, p2);
}

void mix_vision_item(PrefixHash128& hash, const VisionItem& item) {
    mix_u8(hash, static_cast<std::uint8_t>(item.modality));
    mix_i32(hash, item.grid.temporal);
    mix_i32(hash, item.grid.height);
    mix_i32(hash, item.grid.width);
    mix_le64(hash, static_cast<std::uint64_t>(item.patch_begin));
    mix_le64(hash, static_cast<std::uint64_t>(item.patch_count));
    mix_bytes(hash, item.content_digest.data(), item.content_digest.size());
    mix_le32(hash, static_cast<std::uint32_t>(item.timestamps.size()));
    for (double timestamp : item.timestamps) { mix_f64(hash, timestamp); }
    mix_le32(hash, static_cast<std::uint32_t>(item.token_spans.size()));
    for (const TokenSpan& span : item.token_spans) {
        mix_le64(hash, static_cast<std::uint64_t>(span.begin));
        mix_le64(hash, static_cast<std::uint64_t>(span.count));
    }
}

std::size_t item_end(const VisionItem& item) {
    if (item.token_spans.empty()) { return 0; }
    const TokenSpan& last = item.token_spans.back();
    return last.begin + last.count;
}

PrefixHash128 initial_hash() { return PrefixHash128{kFnvOffset64, kFnvOffset64 ^ kChain1Xor}; }

// Represented inputs of one prefix: three position axes and the Vision items whose last
// consumer completes the hashed token.
struct HashInputs {
    const TokenId* tokens       = nullptr;
    const std::uint8_t* types   = nullptr;
    const std::int32_t* axis[3] = {};
    std::span<const VisionItem> items;
};

// Item cursor of the hash recurrence after it has consumed tokens [0, count). The recurrence
// visits items in list order: an empty item is skipped when reached, and a nonempty item is
// mixed at the token where it ends, so an item ending before the cursor reaches it, or after
// count, holds the cursor.
std::size_t item_cursor_after(std::span<const VisionItem> items, std::size_t count) {
    if (count == 0) { return 0; }
    std::size_t cursor  = 0;
    std::size_t arrived = 1;
    while (cursor < items.size()) {
        const VisionItem& item = items[cursor];
        if (!item.token_spans.empty()) {
            const std::size_t end = item_end(item);
            if (end < arrived || end > count) { break; }
            arrived = end;
        }
        ++cursor;
    }
    return cursor;
}

// Advances `hash` (the hash of tokens [0, from)) through tokens [from, to), calling
// sink(k, hash) after token k - 1. This is the single hash recurrence of every prefix hash.
template <class Sink>
PrefixHash128 extend_hash(PrefixHash128 hash, const HashInputs& in, std::size_t from,
                          std::size_t to, Sink&& sink) {
    std::size_t item_cursor = item_cursor_after(in.items, from);
    for (std::size_t k = from + 1; k <= to; ++k) {
        const std::size_t i = k - 1;
        mix_token(hash, in.tokens[i], in.types[i], in.axis[0][i], in.axis[1][i], in.axis[2][i]);
        while (item_cursor < in.items.size()) {
            const VisionItem& item = in.items[item_cursor];
            if (item.token_spans.empty()) {
                ++item_cursor;
                continue;
            }
            if (item_end(item) != k) { break; }
            mix_vision_item(hash, item);
            ++item_cursor;
        }
        sink(k, hash);
    }
    return hash;
}

HashInputs resident_inputs(std::span<const TokenId> tokens,
                           const ResidentPrefixIdentity& identity) {
    return HashInputs{
        .tokens = tokens.data(),
        .types  = identity.token_types().data(),
        .axis   = {identity.positions(0).data(), identity.positions(1).data(),
                   identity.positions(2).data()},
        .items  = identity.vision_items(),
    };
}

static_assert(std::endian::native == std::endian::little,
              "packed prefix identity stores host little-endian integers");

// Serialized identity is little-endian; on this little-endian host every scalar and array is a
// direct copy, with one bounds check per field.
struct Writer {
    std::uint8_t* p   = nullptr;
    std::uint8_t* end = nullptr;

    void bytes(const void* data, std::size_t n) {
        if (n > static_cast<std::size_t>(end - p)) {
            throw std::logic_error("prefix identity pack overflow");
        }
        if (n != 0) { std::memcpy(p, data, n); }
        p += n;
    }

    void u8(std::uint8_t value) { bytes(&value, sizeof(value)); }

    void u32(std::uint32_t value) { bytes(&value, sizeof(value)); }

    void u64(std::uint64_t value) { bytes(&value, sizeof(value)); }

    void i32(std::int32_t value) { bytes(&value, sizeof(value)); }
};

struct Reader {
    const std::uint8_t* p   = nullptr;
    const std::uint8_t* end = nullptr;

    [[nodiscard]] std::size_t remain() const { return static_cast<std::size_t>(end - p); }

    void bytes(void* data, std::size_t n) {
        if (n > remain()) { throw std::logic_error("prefix identity unpack overflow"); }
        if (n != 0) { std::memcpy(data, p, n); }
        p += n;
    }

    template <class T>
    [[nodiscard]] T scalar() {
        T value{};
        bytes(&value, sizeof(value));
        return value;
    }

    [[nodiscard]] std::uint8_t u8() { return scalar<std::uint8_t>(); }

    [[nodiscard]] std::uint32_t u32() { return scalar<std::uint32_t>(); }

    [[nodiscard]] std::uint64_t u64() { return scalar<std::uint64_t>(); }

    [[nodiscard]] std::int32_t i32() { return scalar<std::int32_t>(); }
};

bool same_grid(const VisionGrid& left, const VisionGrid& right) {
    return left.temporal == right.temporal && left.height == right.height &&
           left.width == right.width;
}

bool same_spans(const std::vector<TokenSpan>& left, const std::vector<TokenSpan>& right) {
    return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin(),
                                                     [](const TokenSpan& a, const TokenSpan& b) {
                                                         return a.begin == b.begin &&
                                                                a.count == b.count;
                                                     });
}

bool same_item(const VisionItem& left, const VisionItem& right) {
    return left.modality == right.modality && same_grid(left.grid, right.grid) &&
           left.patch_begin == right.patch_begin && left.patch_count == right.patch_count &&
           left.content_digest == right.content_digest && left.timestamps == right.timestamps &&
           same_spans(left.token_spans, right.token_spans);
}

bool prefix_item_count(std::span<const VisionItem> items, std::size_t tokens, std::size_t* count) {
    *count          = 0;
    bool saw_suffix = false;
    for (const VisionItem& item : items) {
        if (item.token_spans.empty()) { return false; }
        const TokenSpan& first = item.token_spans.front();
        const TokenSpan& last  = item.token_spans.back();
        if (first.count == 0 || last.count == 0 ||
            last.begin > std::numeric_limits<std::size_t>::max() - last.count) {
            return false;
        }
        const std::size_t end = last.begin + last.count;
        if (end <= tokens) {
            if (saw_suffix) { return false; }
            ++*count;
        } else if (first.begin >= tokens) {
            saw_suffix = true;
        } else {
            // A reusable frontier may not divide the consumers of one Vision item.
            return false;
        }
    }
    return true;
}

// Whether the Vision items completed within the first `count` positions agree, and neither list
// has an item divided by `count`.
bool prefix_items_equal(std::span<const VisionItem> incoming, std::span<const VisionItem> resident,
                        std::size_t count) {
    std::size_t incoming_items = 0;
    std::size_t resident_items = 0;
    if (!prefix_item_count(incoming, count, &incoming_items) ||
        !prefix_item_count(resident, count, &resident_items) || incoming_items != resident_items) {
        return false;
    }
    for (std::size_t i = 0; i < incoming_items; ++i) {
        if (!same_item(incoming[i], resident[i])) { return false; }
    }
    return true;
}

// The packed layout: u32 token count T, u32 item count, T token types, the three position axes
// of T int32 each, then the items. Reads the counts and checks the per-token payload is present.
struct PackedTokens {
    std::uint32_t token_count = 0;
    std::uint32_t item_count  = 0;
};

PackedTokens read_packed_tokens(Reader& r) {
    PackedTokens out;
    out.token_count = r.u32();
    out.item_count  = r.u32();
    const std::uint64_t token_need =
        static_cast<std::uint64_t>(out.token_count) +
        3ULL * static_cast<std::uint64_t>(out.token_count) * sizeof(std::int32_t);
    if ((out.token_count != 0 &&
         token_need / out.token_count != 1ULL + 3ULL * sizeof(std::int32_t)) ||
        r.remain() < token_need) {
        throw std::logic_error("prefix identity unpack token payload is truncated");
    }
    return out;
}

void read_vision_items(Reader& r, std::uint32_t item_count, std::vector<VisionItem>& items) {
    constexpr std::uint64_t kMinVisionItemBytes = 1 + 12 + 16 + 32 + 4 + 4;
    if (item_count != 0 && r.remain() / kMinVisionItemBytes < item_count) {
        throw std::logic_error("prefix identity unpack vision list is truncated");
    }
    items.resize(item_count);
    for (VisionItem& item : items) {
        item.modality      = static_cast<PromptModality>(r.u8());
        item.grid.temporal = r.i32();
        item.grid.height   = r.i32();
        item.grid.width    = r.i32();
        item.patch_begin   = static_cast<std::size_t>(r.u64());
        item.patch_count   = static_cast<std::size_t>(r.u64());
        r.bytes(item.content_digest.data(), item.content_digest.size());
        const std::uint32_t timestamp_count = r.u32();
        if (timestamp_count != 0 && r.remain() / sizeof(double) < timestamp_count) {
            throw std::logic_error("prefix identity unpack timestamps are truncated");
        }
        item.timestamps.resize(timestamp_count);
        r.bytes(item.timestamps.data(), item.timestamps.size() * sizeof(double));
        const std::uint32_t span_count = r.u32();
        if (span_count != 0 && r.remain() / 16 < span_count) {
            throw std::logic_error("prefix identity unpack token spans are truncated");
        }
        item.token_spans.resize(span_count);
        for (TokenSpan& span : item.token_spans) {
            span.begin = static_cast<std::size_t>(r.u64());
            span.count = static_cast<std::size_t>(r.u64());
        }
    }
    if (r.p != r.end) { throw std::logic_error("prefix identity unpack trailing bytes"); }
}

ResidentPrefixIdentity unpacked(std::span<const std::byte> packed) {
    ResidentPrefixIdentity identity;
    identity.unpack(packed.data(), packed.size());
    return identity;
}

class FamilyIdentityCodec final : public kv_tiers::PrefixIdentityCodec {
public:
    [[nodiscard]] bool valid(std::span<const std::byte> identity,
                             std::size_t tokens) const noexcept override {
        try {
            return unpacked(identity).size() == tokens;
        } catch (...) { return false; }
    }

    [[nodiscard]] PrefixHash128 hash_at(kv_tiers::StoredPrefix prefix,
                                        std::size_t count) const override {
        return prefix_hash_at(prefix.tokens, unpacked(prefix.identity), count);
    }

    [[nodiscard]] std::size_t longest_matching_prefix(kv_tiers::StoredPrefix left,
                                                      kv_tiers::StoredPrefix right,
                                                      std::size_t limit) const override {
        return detail::longest_matching_prefix(left.tokens, unpacked(left.identity), right.tokens,
                                               unpacked(right.identity), limit);
    }
};

} // namespace

void ResidentPrefixIdentity::reserve(std::size_t tokens) {
    token_types_.reserve(tokens);
    for (auto& axis : positions_) { axis.reserve(tokens); }
}

void ResidentPrefixIdentity::clear() noexcept {
    token_types_.clear();
    for (auto& axis : positions_) { axis.clear(); }
    vision_items_.clear();
}

void ResidentPrefixIdentity::assign(const PreparedPromptData& prompt) {
    const std::size_t tokens = prompt.token_ids.size();
    if (prompt.token_types.size() != tokens || prompt.positions.size() != 3 * tokens) {
        throw std::invalid_argument("prepared prompt identity metadata has an invalid shape");
    }
    token_types_ = prompt.token_types;
    for (std::size_t axis = 0; axis < positions_.size(); ++axis) {
        const auto begin = prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * tokens);
        positions_[axis].assign(begin, begin + static_cast<std::ptrdiff_t>(tokens));
    }
    vision_items_ = prompt.vision_items;
}

void ResidentPrefixIdentity::append_generated(std::size_t count, std::int32_t rope_delta) {
    const std::size_t begin = size();
    if (count > std::numeric_limits<std::size_t>::max() - begin) {
        throw std::overflow_error("generated prefix identity length overflows size_t");
    }
    for (std::size_t offset = 0; offset < count; ++offset) {
        const std::size_t index = begin + offset;
        if (index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::overflow_error("generated prefix position exceeds int32");
        }
        const std::int64_t position = static_cast<std::int64_t>(index) + rope_delta;
        if (position < std::numeric_limits<std::int32_t>::min() ||
            position > std::numeric_limits<std::int32_t>::max()) {
            throw std::overflow_error("generated MRoPE position exceeds int32");
        }
        token_types_.push_back(0);
        for (auto& axis : positions_) { axis.push_back(static_cast<std::int32_t>(position)); }
    }
}

void ResidentPrefixIdentity::truncate(std::size_t tokens) {
    if (tokens > size()) {
        throw std::out_of_range("cannot extend resident prefix identity by truncation");
    }
    std::size_t retained_items = 0;
    if (!prefix_item_count(vision_items_, tokens, &retained_items)) {
        throw std::logic_error("resident prefix truncation divides a Vision item");
    }
    token_types_.resize(tokens);
    for (auto& axis : positions_) { axis.resize(tokens); }
    vision_items_.resize(retained_items);
}

bool ResidentPrefixIdentity::matches(const PreparedPromptData& prompt, std::size_t count) const {
    const std::size_t prompt_tokens = prompt.token_ids.size();
    if (count > prompt_tokens || count > size() || prompt.token_types.size() != prompt_tokens ||
        prompt.positions.size() != 3 * prompt_tokens) {
        return false;
    }
    if (!std::equal(prompt.token_types.begin(),
                    prompt.token_types.begin() + static_cast<std::ptrdiff_t>(count),
                    token_types_.begin())) {
        return false;
    }
    for (std::size_t axis = 0; axis < positions_.size(); ++axis) {
        const auto begin =
            prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * prompt_tokens);
        if (!std::equal(begin, begin + static_cast<std::ptrdiff_t>(count),
                        positions_[axis].begin())) {
            return false;
        }
    }

    return prefix_items_equal(prompt.vision_items, vision_items_, count);
}

std::size_t longest_matching_prefix(std::span<const TokenId> left_tokens,
                                    const ResidentPrefixIdentity& left,
                                    std::span<const TokenId> right_tokens,
                                    const ResidentPrefixIdentity& right, std::size_t limit) {
    std::size_t count =
        std::min({limit, left_tokens.size(), right_tokens.size(), left.size(), right.size()});
    std::size_t matched = 0;
    while (matched < count && left_tokens[matched] == right_tokens[matched] &&
           left.token_types()[matched] == right.token_types()[matched] &&
           left.positions(0)[matched] == right.positions(0)[matched] &&
           left.positions(1)[matched] == right.positions(1)[matched] &&
           left.positions(2)[matched] == right.positions(2)[matched]) {
        ++matched;
    }
    count                  = matched;
    const auto left_items  = left.vision_items();
    const auto right_items = right.vision_items();
    for (std::size_t i = 0; i < std::max(left_items.size(), right_items.size()); ++i) {
        const VisionItem* a       = i < left_items.size() ? &left_items[i] : nullptr;
        const VisionItem* b       = i < right_items.size() ? &right_items[i] : nullptr;
        const std::size_t a_begin = a ? a->token_spans.front().begin : count;
        const std::size_t b_begin = b ? b->token_spans.front().begin : count;
        const std::size_t begin   = std::min(a_begin, b_begin);
        if (begin >= count) { break; }
        if (a == nullptr || b == nullptr || !same_item(*a, *b) || item_end(*a) > count ||
            item_end(*b) > count) {
            count = begin;
            break;
        }
    }
    return count;
}

bool prefix_items_complete_at(const std::vector<VisionItem>& items, std::size_t tokens) {
    std::size_t count = 0;
    return prefix_item_count(items, tokens, &count);
}

bool prefix_matches(const PreparedPromptData& prompt, const std::vector<TokenId>& resident_tokens,
                    const ResidentPrefixIdentity& resident_identity, std::size_t count) {
    if (count > prompt.token_ids.size() || count > resident_tokens.size()) { return false; }
    return std::equal(prompt.token_ids.begin(),
                      prompt.token_ids.begin() + static_cast<std::ptrdiff_t>(count),
                      resident_tokens.begin()) &&
           resident_identity.matches(prompt, count);
}

std::size_t ResidentPrefixIdentity::packed_bytes() const {
    std::size_t bytes = 8; // token_count, vision_item_count
    bytes += token_types_.size();
    bytes += 3 * token_types_.size() * sizeof(std::int32_t);
    for (const VisionItem& item : vision_items_) {
        bytes +=
            1 + 12 + 16 + 32 + 4 + item.timestamps.size() * 8 + 4 + item.token_spans.size() * 16;
    }
    return bytes;
}

void ResidentPrefixIdentity::pack(void* dst) const {
    // The packed form always carries its 8-byte header, so a destination is always required.
    if (dst == nullptr) { throw std::invalid_argument("prefix identity pack destination is null"); }
    auto* raw = static_cast<std::uint8_t*>(dst);
    Writer w{raw, raw + packed_bytes()};
    w.u32(static_cast<std::uint32_t>(token_types_.size()));
    w.u32(static_cast<std::uint32_t>(vision_items_.size()));
    w.bytes(token_types_.data(), token_types_.size());
    for (const auto& axis : positions_) {
        w.bytes(axis.data(), axis.size() * sizeof(std::int32_t));
    }
    for (const VisionItem& item : vision_items_) {
        w.u8(static_cast<std::uint8_t>(item.modality));
        w.i32(item.grid.temporal);
        w.i32(item.grid.height);
        w.i32(item.grid.width);
        w.u64(static_cast<std::uint64_t>(item.patch_begin));
        w.u64(static_cast<std::uint64_t>(item.patch_count));
        w.bytes(item.content_digest.data(), item.content_digest.size());
        w.u32(static_cast<std::uint32_t>(item.timestamps.size()));
        w.bytes(item.timestamps.data(), item.timestamps.size() * sizeof(double));
        w.u32(static_cast<std::uint32_t>(item.token_spans.size()));
        for (const TokenSpan& span : item.token_spans) {
            w.u64(static_cast<std::uint64_t>(span.begin));
            w.u64(static_cast<std::uint64_t>(span.count));
        }
    }
    if (w.p != w.end) { throw std::logic_error("prefix identity pack size mismatch"); }
}

void ResidentPrefixIdentity::unpack(const void* src, std::size_t bytes) {
    if (src == nullptr && bytes != 0) {
        throw std::invalid_argument("prefix identity unpack source is null");
    }
    const auto* raw = static_cast<const std::uint8_t*>(src);
    Reader r{raw, raw + bytes};
    const PackedTokens counts = read_packed_tokens(r);
    token_types_.resize(counts.token_count);
    r.bytes(token_types_.data(), token_types_.size());
    for (auto& axis : positions_) {
        axis.resize(counts.token_count);
        r.bytes(axis.data(), axis.size() * sizeof(std::int32_t));
    }
    read_vision_items(r, counts.item_count, vision_items_);
}

bool packed_identity_matches(const PreparedPromptData& prompt, std::span<const std::byte> packed,
                             std::size_t count) {
    const auto* raw = reinterpret_cast<const std::uint8_t*>(packed.data());
    Reader r{raw, raw + packed.size()};
    const PackedTokens counts       = read_packed_tokens(r);
    const std::size_t prompt_tokens = prompt.token_ids.size();
    const std::size_t stored_tokens = counts.token_count;
    if (count > prompt_tokens || count > stored_tokens ||
        prompt.token_types.size() != prompt_tokens ||
        prompt.positions.size() != 3 * prompt_tokens) {
        return false;
    }
    // Little-endian int32 axes compare bytewise; the packed arrays need not be aligned.
    const std::uint8_t* types = r.p;
    if (count != 0 && std::memcmp(prompt.token_types.data(), types, count) != 0) { return false; }
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const std::uint8_t* stored =
            types + stored_tokens + axis * stored_tokens * sizeof(std::int32_t);
        if (count != 0 && std::memcmp(prompt.positions.data() + axis * prompt_tokens, stored,
                                      count * sizeof(std::int32_t)) != 0) {
            return false;
        }
    }
    r.p += stored_tokens + 3 * stored_tokens * sizeof(std::int32_t);
    std::vector<VisionItem> items;
    read_vision_items(r, counts.item_count, items);
    return prefix_items_equal(prompt.vision_items, items, count);
}

kv_tiers::PrefixQuery prefix_query(const PreparedPromptData& prompt,
                                   std::span<const PrefixHash128> hash_chain,
                                   const kv_tiers::ReuseBackendPolicy& policy) {
    return kv_tiers::PrefixQuery{
        .tokens     = prompt.token_ids,
        .hash_chain = hash_chain,
        .policy     = policy,
        .identity_matches =
            [&prompt](std::span<const std::byte> packed, std::size_t count) {
                return packed_identity_matches(prompt, packed, count);
            },
    };
}

const kv_tiers::PrefixIdentityCodec& prefix_identity_codec() noexcept {
    static const FamilyIdentityCodec codec;
    return codec;
}

void ResidentPrefixIdentity::test_tamper_content_digest(std::size_t item, std::uint8_t byte) {
    if (item >= vision_items_.size()) {
        throw std::out_of_range("prefix identity vision item is out of range");
    }
    vision_items_[item].content_digest[0] = byte;
}

std::vector<PrefixHash128> prefix_hash_chain(const PreparedPromptData& prompt) {
    const std::size_t tokens = prompt.token_ids.size();
    if (prompt.token_types.size() != tokens || prompt.positions.size() != 3 * tokens) {
        throw std::invalid_argument("prepared prompt identity metadata has an invalid shape");
    }
    const HashInputs inputs{
        .tokens = prompt.token_ids.data(),
        .types  = prompt.token_types.data(),
        .axis   = {prompt.positions.data(), prompt.positions.data() + tokens,
                   prompt.positions.data() + 2 * tokens},
        .items  = prompt.vision_items,
    };
    std::vector<PrefixHash128> chain(tokens + 1);
    chain[0] = initial_hash();
    (void)extend_hash(chain[0], inputs, 0, tokens,
                      [&chain](std::size_t k, const PrefixHash128& hash) { chain[k] = hash; });
    return chain;
}

PrefixHash128 prefix_hash_at(std::span<const TokenId> tokens,
                             const ResidentPrefixIdentity& identity, std::size_t count) {
    if (count > tokens.size() || count > identity.size()) {
        throw std::out_of_range("prefix hash count exceeds resident identity");
    }
    return extend_hash(initial_hash(), resident_inputs(tokens, identity), 0, count,
                       [](std::size_t, const PrefixHash128&) {});
}

void ResidentPrefixHashes::reserve(std::size_t tokens) {
    if (tokens == std::numeric_limits<std::size_t>::max()) {
        throw std::length_error("resident prefix hash reservation overflows size_t");
    }
    hashes_.reserve(tokens + 1);
}

void ResidentPrefixHashes::assign(std::span<const PrefixHash128> chain) {
    if (chain.empty() || chain.front() != initial_hash()) {
        throw std::invalid_argument("resident prefix hashes must start at the empty prefix");
    }
    hashes_.assign(chain.begin(), chain.end());
}

PrefixHash128 ResidentPrefixHashes::at(std::span<const TokenId> tokens,
                                       const ResidentPrefixIdentity& identity, std::size_t count) {
    if (count > tokens.size() || count > identity.size()) {
        throw std::out_of_range("prefix hash count exceeds resident identity");
    }
    if (count < hashes_.size()) { return hashes_[count]; }
    if (hashes_.empty()) { hashes_.push_back(initial_hash()); }
    const std::size_t from = hashes_.size() - 1;
    hashes_.reserve(count + 1);
    return extend_hash(hashes_.back(), resident_inputs(tokens, identity), from, count,
                       [this](std::size_t, const PrefixHash128& hash) { hashes_.push_back(hash); });
}

} // namespace ninfer::targets::qwen3_6::detail
