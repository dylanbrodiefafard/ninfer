#include "targets/qwen3_6/impl/frontend/processor.h"

#include "media/decode/decode.h"
#include "targets/qwen3_6/impl/frontend/digest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_6::frontend_internal {
namespace {

constexpr int kPatch                    = 16;
constexpr int kTemporal                 = 2;
constexpr int kMerge                    = 2;
constexpr int kFactor                   = kPatch * kMerge;
constexpr int kPatchFeatures            = 3 * kTemporal * kPatch * kPatch;
constexpr int kImageToken               = 248056;
constexpr int kVideoToken               = 248057;
constexpr std::string_view kImagePad    = "<|image_pad|>";
constexpr std::string_view kVideoPad    = "<|video_pad|>";
constexpr std::string_view kVisionStart = "<|vision_start|>";
constexpr std::string_view kVisionEnd   = "<|vision_end|>";

struct Size {
    int h = 0;
    int w = 0;
};

struct Prepared {
    VisionItem item;
    std::vector<float> patches;
};

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::invalid_argument(std::string(label) + " overflow");
    }
    return a * b;
}

int round_even(double value) { return static_cast<int>(std::nearbyint(value)); }

Size smart_resize_image(int height, int width, std::uint64_t min_pixels, std::uint64_t max_pixels) {
    if (height <= 0 || width <= 0 || min_pixels == 0 || max_pixels < min_pixels) {
        throw std::invalid_argument("invalid image resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("image aspect ratio must be at most 200");
    }
    int h                    = round_even(static_cast<double>(height) / kFactor) * kFactor;
    int w                    = round_even(static_cast<double>(width) / kFactor) * kFactor;
    const std::uint64_t area = checked_mul(std::max(h, 0), std::max(w, 0), "image area");
    if (area > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
        h = std::max(kFactor, static_cast<int>(std::floor(height / beta / kFactor)) * kFactor);
        w = std::max(kFactor, static_cast<int>(std::floor(width / beta / kFactor)) * kFactor);
    } else if (area < min_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        h = static_cast<int>(std::ceil(height * beta / kFactor)) * kFactor;
        w = static_cast<int>(std::ceil(width * beta / kFactor)) * kFactor;
    }
    return {h, w};
}

Size smart_resize_video(int frames, int height, int width, std::uint64_t min_pixels,
                        std::uint64_t max_pixels) {
    if (frames <= 0 || height < kFactor || width < kFactor || min_pixels == 0 ||
        max_pixels < min_pixels) {
        throw std::invalid_argument("invalid video resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("video aspect ratio must be at most 200");
    }
    int h                      = round_even(static_cast<double>(height) / kFactor) * kFactor;
    int w                      = round_even(static_cast<double>(width) / kFactor) * kFactor;
    const int padded_frames    = ((frames + kTemporal - 1) / kTemporal) * kTemporal;
    const std::uint64_t volume = checked_mul(
        static_cast<std::uint64_t>(padded_frames),
        checked_mul(static_cast<std::uint64_t>(h), static_cast<std::uint64_t>(w), "video area"),
        "video pixels");
    if (volume > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(frames) * height * width / max_pixels);
        h = std::max(kFactor, static_cast<int>(std::floor(height / beta / kFactor)) * kFactor);
        w = std::max(kFactor, static_cast<int>(std::floor(width / beta / kFactor)) * kFactor);
    } else if (volume < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(frames) * height * width));
        h                 = static_cast<int>(std::ceil(height * beta / kFactor)) * kFactor;
        w                 = static_cast<int>(std::ceil(width * beta / kFactor)) * kFactor;
    }
    return {h, w};
}

// Pillow's precompute_coeffs bounds the filter window with (int)(x + 0.5): truncation toward zero
// after a half offset, not round-half-away-from-zero. Reference preprocessing parity requires the
// identical window bounds, including for negative x before the caller clamps to zero.
int pil_window_bound(double x) {
    // NOLINTNEXTLINE(bugprone-incorrect-roundings): exact Pillow window-bound arithmetic.
    return static_cast<int>(x + 0.5);
}

double cubic(double x) {
    // Torchvision's antialiased bicubic path uses the Keys/Pillow coefficient.
    constexpr double a = -0.5;
    x                  = std::abs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return (((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a); }
    return 0.0;
}

struct Coefficients {
    std::vector<int> starts;
    std::vector<int> offsets;
    std::vector<float> weights;
};

Coefficients coefficients(int input, int output) {
    Coefficients out;
    out.starts.resize(static_cast<std::size_t>(output));
    out.offsets.resize(static_cast<std::size_t>(output) + 1);
    const double scale    = static_cast<double>(input) / output;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support  = 2.0 * (scale >= 1.0 ? scale : 1.0);
    for (int dst = 0; dst < output; ++dst) {
        const double center = scale * (dst + 0.5);
        const int begin     = std::max(pil_window_bound(center - support), 0);
        const int size      = std::min(pil_window_bound(center + support), input) - begin;
        out.starts[static_cast<std::size_t>(dst)]  = begin;
        out.offsets[static_cast<std::size_t>(dst)] = static_cast<int>(out.weights.size());
        double sum                                 = 0.0;
        for (int j = 0; j < size; ++j) {
            const double weight = cubic((j + begin - center + 0.5) * invscale);
            out.weights.push_back(static_cast<float>(weight));
            sum += weight;
        }
        if (sum == 0.0) { throw std::runtime_error("bicubic resize produced zero weights"); }
        const int first = out.offsets[static_cast<std::size_t>(dst)];
        for (std::size_t i = static_cast<std::size_t>(first); i < out.weights.size(); ++i) {
            out.weights[i] = static_cast<float>(out.weights[i] / sum);
        }
    }
    out.offsets[static_cast<std::size_t>(output)] = static_cast<int>(out.weights.size());
    return out;
}

media::decode::Image resize_bicubic(const media::decode::Image& input, Size size) {
    if (input.width == size.w && input.height == size.h) { return input; }
    const Coefficients horizontal = coefficients(input.width, size.w);
    const Coefficients vertical   = coefficients(input.height, size.h);
    std::vector<std::uint8_t> temp(static_cast<std::size_t>(input.height) * size.w * 3);
    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < size.w; ++x) {
            const int first = horizontal.offsets[static_cast<std::size_t>(x)];
            const int last  = horizontal.offsets[static_cast<std::size_t>(x) + 1];
            for (int c = 0; c < 3; ++c) {
                float value = 0.0f;
                for (int i = first; i < last; ++i) {
                    const int source =
                        std::clamp(horizontal.starts[static_cast<std::size_t>(x)] + (i - first), 0,
                                   input.width - 1);
                    value +=
                        horizontal.weights[static_cast<std::size_t>(i)] *
                        input.rgb[(static_cast<std::size_t>(y) * input.width + source) * 3 + c];
                }
                temp[(static_cast<std::size_t>(y) * size.w + x) * 3 + c] =
                    static_cast<std::uint8_t>(std::clamp(round_even(value), 0, 255));
            }
        }
    }

    media::decode::Image out;
    out.width  = size.w;
    out.height = size.h;
    out.rgb.resize(static_cast<std::size_t>(size.h) * size.w * 3);
    for (int y = 0; y < size.h; ++y) {
        const int first = vertical.offsets[static_cast<std::size_t>(y)];
        const int last  = vertical.offsets[static_cast<std::size_t>(y) + 1];
        for (int x = 0; x < size.w; ++x) {
            for (int c = 0; c < 3; ++c) {
                float value = 0.0f;
                for (int i = first; i < last; ++i) {
                    const int source =
                        std::clamp(vertical.starts[static_cast<std::size_t>(y)] + (i - first), 0,
                                   input.height - 1);
                    value += vertical.weights[static_cast<std::size_t>(i)] *
                             temp[(static_cast<std::size_t>(source) * size.w + x) * 3 + c];
                }
                out.rgb[(static_cast<std::size_t>(y) * size.w + x) * 3 + c] =
                    static_cast<std::uint8_t>(std::clamp(round_even(value), 0, 255));
            }
        }
    }
    return out;
}

float normalized(const media::decode::Image& image, int y, int x, int channel) {
    return static_cast<float>(
               image.rgb[(static_cast<std::size_t>(y) * image.width + x) * 3 + channel]) /
               127.5f -
           1.0f;
}

void append_patch(const std::vector<const media::decode::Image*>& frames, int grid_y, int grid_x,
                  std::vector<float>& out) {
    for (int channel = 0; channel < 3; ++channel) {
        for (int temporal = 0; temporal < kTemporal; ++temporal) {
            const media::decode::Image& frame = *frames[static_cast<std::size_t>(temporal)];
            for (int y = 0; y < kPatch; ++y) {
                for (int x = 0; x < kPatch; ++x) {
                    out.push_back(
                        normalized(frame, grid_y * kPatch + y, grid_x * kPatch + x, channel));
                }
            }
        }
    }
}

void add_budget(PreprocessStats& stats, const VisionItem& item);
void enforce_media_resource_limits(const PreprocessStats& stats, const ProcessorOptions& options);

Prepared prepare_image(const ChatPart& part, const ProcessorOptions& options,
                       const media::decode::Policy& policy, PreprocessStats& stats) {
    media::decode::Image image = media::decode::decode_image(part.media.bytes, policy);
    const Size size = smart_resize_image(image.height, image.width, options.image_min_pixels,
                                         options.image_max_pixels);
    const int gh    = size.h / kPatch;
    const int gw    = size.w / kPatch;
    Prepared out;
    out.item.modality = Modality::Image;
    out.item.grid     = {1, gh, gw};
    add_budget(stats, out.item);
    enforce_media_resource_limits(stats, options);
    image = resize_bicubic(image, size);
    out.patches.reserve(static_cast<std::size_t>(gh) * gw * kPatchFeatures);
    const std::vector<const media::decode::Image*> frames{&image, &image};
    for (int block_y = 0; block_y < gh / kMerge; ++block_y) {
        for (int block_x = 0; block_x < gw / kMerge; ++block_x) {
            for (int merge_y = 0; merge_y < kMerge; ++merge_y) {
                for (int merge_x = 0; merge_x < kMerge; ++merge_x) {
                    append_patch(frames, block_y * kMerge + merge_y, block_x * kMerge + merge_x,
                                 out.patches);
                }
            }
        }
    }
    return out;
}

Prepared prepare_video(const ChatPart& part, const ProcessorOptions& options,
                       const media::decode::Policy& policy, PreprocessStats& stats) {
    media::decode::Video video =
        media::decode::decode_video(part.media.bytes, policy, options.video_fps,
                                    options.video_min_frames, options.video_max_frames);
    const Size size =
        smart_resize_video(static_cast<int>(video.frames.size()), video.height, video.width,
                           options.video_min_pixels, options.video_max_pixels);
    const bool pad_temporal = video.frames.size() % kTemporal != 0;
    const int gt            = static_cast<int>((video.frames.size() + kTemporal - 1) / kTemporal);
    const int gh            = size.h / kPatch;
    const int gw            = size.w / kPatch;
    Prepared out;
    out.item.modality = Modality::Video;
    out.item.grid     = {gt, gh, gw};
    add_budget(stats, out.item);
    enforce_media_resource_limits(stats, options);
    for (media::decode::Image& frame : video.frames) { frame = resize_bicubic(frame, size); }
    if (pad_temporal) { video.frames.push_back(video.frames.back()); }
    out.item.timestamps.reserve(static_cast<std::size_t>(gt));
    std::vector<int> timestamp_indices = video.indices;
    if (timestamp_indices.size() % kTemporal != 0) {
        timestamp_indices.push_back(timestamp_indices.back());
    }
    for (int t = 0; t < gt; ++t) {
        const std::size_t first_index = static_cast<std::size_t>(t) * kTemporal;
        out.item.timestamps.push_back(static_cast<double>(timestamp_indices[first_index] +
                                                          timestamp_indices[first_index + 1]) /
                                      (2.0 * video.fps));
    }
    out.patches.reserve(static_cast<std::size_t>(gt) * gh * gw * kPatchFeatures);
    for (int t = 0; t < gt; ++t) {
        const std::vector<const media::decode::Image*> frames{
            &video.frames[static_cast<std::size_t>(t) * kTemporal],
            &video.frames[(static_cast<std::size_t>(t) * kTemporal) + 1]};
        for (int block_y = 0; block_y < gh / kMerge; ++block_y) {
            for (int block_x = 0; block_x < gw / kMerge; ++block_x) {
                for (int merge_y = 0; merge_y < kMerge; ++merge_y) {
                    for (int merge_x = 0; merge_x < kMerge; ++merge_x) {
                        append_patch(frames, block_y * kMerge + merge_y, block_x * kMerge + merge_x,
                                     out.patches);
                    }
                }
            }
        }
    }
    return out;
}

std::vector<const ChatPart*> media_parts(const std::vector<ChatMessage>& messages) {
    std::vector<const ChatPart*> out;
    for (const ChatMessage& message : messages) {
        if (message.role == ChatRole::System || message.role == ChatRole::Developer) {
            if (message.has_media()) {
                throw std::invalid_argument(
                    "system and developer messages cannot contain images or videos");
            }
            continue;
        }
        if (message.role != ChatRole::User && message.role != ChatRole::Assistant &&
            message.role != ChatRole::Tool) {
            throw std::invalid_argument("unsupported chat role value");
        }
        for (const ChatPart& part : message.parts) {
            if (part.kind != ChatPartKind::Text) { out.push_back(&part); }
        }
    }
    return out;
}

std::string repeat(std::string_view value, std::uint64_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / value.size()) {
        throw std::invalid_argument("vision placeholder expansion is too large");
    }
    std::string out;
    out.reserve(static_cast<std::size_t>(count) * value.size());
    for (std::uint64_t i = 0; i < count; ++i) { out += value; }
    return out;
}

std::string placeholder(const VisionItem& item) {
    const std::uint64_t frame_tokens =
        static_cast<std::uint64_t>(item.grid.h / kMerge) * (item.grid.w / kMerge);
    if (item.modality == Modality::Image) { return repeat(kImagePad, frame_tokens); }
    if (item.timestamps.size() != static_cast<std::size_t>(item.grid.t)) {
        throw std::logic_error("video timestamp count does not match grid");
    }
    std::string out;
    for (double timestamp : item.timestamps) {
        std::ostringstream time;
        time << '<' << std::fixed << std::setprecision(1) << timestamp << " seconds>";
        out += time.str();
        out += kVisionStart;
        out += repeat(kVideoPad, frame_tokens);
        out += kVisionEnd;
    }
    return out;
}

// First occurrence of template markup at or after `from`; client text that merely spells a
// placeholder is literal and never binds media.
std::size_t find_markup(const RenderedChat& rendered, std::string_view needle, std::size_t from) {
    std::size_t position = rendered.text.find(needle, from);
    while (position != std::string::npos) {
        const std::size_t end  = position + needle.size();
        const auto overlapping = std::find_if(
            rendered.literal_spans.begin(), rendered.literal_spans.end(),
            [&](const ByteSpan& span) { return span.begin < end && position < span.end; });
        if (overlapping == rendered.literal_spans.end()) { return position; }
        position = rendered.text.find(needle, overlapping->end);
    }
    return std::string::npos;
}

RenderedChat expand_placeholders(RenderedChat rendered, const std::vector<VisionItem>& items) {
    std::size_t search = 0;
    for (const VisionItem& item : items) {
        const std::string_view needle    = item.modality == Modality::Image ? kImagePad : kVideoPad;
        const std::size_t position       = find_markup(rendered, needle, search);
        const std::string_view other     = item.modality == Modality::Image ? kVideoPad : kImagePad;
        const std::size_t other_position = find_markup(rendered, other, search);
        if (position == std::string::npos ||
            (other_position != std::string::npos && other_position < position)) {
            throw std::invalid_argument("chat media order does not match rendered placeholders");
        }
        const std::string replacement = placeholder(item);
        const auto shift_boundary     = [&](std::size_t boundary) {
            const std::size_t end = position + needle.size();
            if (position < boundary && boundary < end) {
                throw std::logic_error("rewrite checkpoint intersects a media placeholder");
            }
            if (end <= boundary) { return boundary - needle.size() + replacement.size(); }
            return boundary;
        };
        if (rendered.rewrite_checkpoint) {
            rendered.rewrite_checkpoint->offset =
                shift_boundary(rendered.rewrite_checkpoint->offset);
        }
        for (std::size_t& offset : rendered.turn_closure_offsets) {
            offset = shift_boundary(offset);
        }
        rendered.text.replace(position, needle.size(), replacement);
        for (ByteSpan& span : rendered.literal_spans) {
            if (span.begin >= position + needle.size()) {
                span.begin = span.begin - needle.size() + replacement.size();
                span.end   = span.end - needle.size() + replacement.size();
            }
        }
        search = position + replacement.size();
    }
    if (find_markup(rendered, kImagePad, search) != std::string::npos ||
        find_markup(rendered, kVideoPad, search) != std::string::npos) {
        throw std::invalid_argument("rendered chat has unbound vision placeholders");
    }
    return rendered;
}

void add_budget(PreprocessStats& stats, const VisionItem& item) {
    const std::uint64_t spatial =
        checked_mul(static_cast<std::uint64_t>(item.grid.h), item.grid.w, "vision spatial grid");
    const std::uint64_t patches =
        checked_mul(static_cast<std::uint64_t>(item.grid.t), spatial, "vision raw patches");
    stats.raw_patches += patches;
    stats.vision_tokens += patches / (static_cast<std::uint64_t>(kMerge) * kMerge);
    stats.attention_pairs += checked_mul(static_cast<std::uint64_t>(item.grid.t),
                                         checked_mul(spatial, spatial, "vision attention pairs"),
                                         "vision attention pairs");
}

void enforce_media_resource_limits(const PreprocessStats& stats, const ProcessorOptions& options) {
    if (stats.media_items > options.max_media_items) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "media item count exceeds processor budget");
    }
    if (stats.raw_patches > options.max_raw_patches) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "vision raw patches exceed processor budget");
    }
    if (stats.vision_tokens > options.max_vision_tokens) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "vision tokens exceed processor budget");
    }
}

void assign_positions(ProcessedInput& output) {
    const std::size_t length = output.input_ids.size();
    output.positions.assign(length * 3, 0);
    auto set = [&](int axis, std::size_t index, std::int32_t value) {
        output.positions[static_cast<std::size_t>(axis) * length + index] = value;
    };
    std::size_t image_index = 0;
    std::size_t video_index = 0;
    int video_t             = 0;
    std::int32_t current    = 0;
    std::int32_t maximum    = 0;
    std::size_t begin       = 0;
    while (begin < length) {
        const std::uint8_t modality = output.token_types[begin];
        std::size_t end             = begin + 1;
        while (end < length && output.token_types[end] == modality) { ++end; }
        if (modality == 0) {
            for (std::size_t i = begin; i < end; ++i) {
                const std::int32_t position = current + static_cast<std::int32_t>(i - begin);
                for (int axis = 0; axis < 3; ++axis) { set(axis, i, position); }
                maximum = std::max(maximum, position);
            }
            current += static_cast<std::int32_t>(end - begin);
        } else {
            VisionItem* item = nullptr;
            int grid_t       = 1;
            if (modality == static_cast<std::uint8_t>(Modality::Image)) {
                while (image_index < output.vision_items.size() &&
                       output.vision_items[image_index].modality != Modality::Image) {
                    ++image_index;
                }
                if (image_index == output.vision_items.size()) {
                    throw std::invalid_argument("more image token runs than image inputs");
                }
                item = &output.vision_items[image_index++];
            } else if (modality == static_cast<std::uint8_t>(Modality::Video)) {
                while (video_index < output.vision_items.size() &&
                       output.vision_items[video_index].modality != Modality::Video) {
                    ++video_index;
                }
                if (video_index == output.vision_items.size()) {
                    throw std::invalid_argument("more video token runs than video temporal grids");
                }
                item = &output.vision_items[video_index];
                if (++video_t == item->grid.t) {
                    ++video_index;
                    video_t = 0;
                }
            } else {
                throw std::invalid_argument("invalid multimodal token type");
            }
            const int gh               = item->grid.h / kMerge;
            const int gw               = item->grid.w / kMerge;
            const std::size_t expected = static_cast<std::size_t>(grid_t) * gh * gw;
            if (end - begin != expected) {
                throw std::invalid_argument("vision placeholder run does not match media grid");
            }
            item->token_spans.push_back(TokenSpan{begin, end - begin});
            std::size_t index = begin;
            for (int t = 0; t < grid_t; ++t) {
                for (int y = 0; y < gh; ++y) {
                    for (int x = 0; x < gw; ++x, ++index) {
                        set(0, index, current + t);
                        set(1, index, current + y);
                        set(2, index, current + x);
                        maximum = std::max({maximum, current + t, current + y, current + x});
                    }
                }
            }
            current += std::max(gh, gw);
        }
        begin = end;
    }
    for (const VisionItem& item : output.vision_items) {
        const std::size_t expected = item.modality == Modality::Image ? 1 : item.grid.t;
        if (item.token_spans.size() != expected) {
            throw std::invalid_argument("media grid count does not match placeholder runs");
        }
    }
    output.rope_delta = maximum + 1 - static_cast<std::int32_t>(length);
}

void validate_special_token(const Tokenizer& tokenizer, std::string_view text, int expected) {
    const std::vector<int> ids = tokenizer.encode(text);
    if (ids.size() != 1 || ids.front() != expected) {
        throw std::invalid_argument(
            "Qwen3.6 tokenizer vision token IDs do not match model contract");
    }
}

// Literal spans of text.substr(begin, end - begin), rebased to begin.
std::vector<ByteSpan> literal_spans_between(std::span<const ByteSpan> spans, std::size_t begin,
                                            std::size_t end) {
    std::vector<ByteSpan> out;
    for (const ByteSpan span : spans) {
        if (span.end <= begin) { continue; }
        if (span.begin >= end) { break; }
        out.push_back(ByteSpan{.begin = std::max(span.begin, begin) - begin,
                               .end   = std::min(span.end, end) - begin});
    }
    return out;
}

void append_turn_closure_frontiers(EncodedChat& encoded, const Tokenizer& tokenizer,
                                   const RenderedChat& rendered) {
    encoded.turn_closure_frontiers.reserve(rendered.turn_closure_offsets.size());
    std::size_t byte_begin  = 0;
    std::size_t token_begin = 0;
    for (const std::size_t offset : rendered.turn_closure_offsets) {
        if (offset < byte_begin || offset > rendered.text.size()) {
            throw std::logic_error("turn closure byte offsets are outside the ordered chat");
        }
        if (rendered.rewrite_checkpoint && encoded.rewrite_checkpoint &&
            offset == rendered.rewrite_checkpoint->offset) {
            encoded.turn_closure_frontiers.push_back(encoded.rewrite_checkpoint->frontier);
            byte_begin  = offset;
            token_begin = encoded.rewrite_checkpoint->frontier;
            continue;
        }
        if (offset == 0) { continue; }
        // Each boundary ends the assistant header's newline or its `<think>` added token, a Qwen
        // tokenization boundary. Encode disjoint intervals, including any normalization the
        // tokenizer applies, and check them against the full encoding instead of re-encoding
        // history for every assistant turn.
        const std::vector<int> interval = tokenizer.encode(
            std::string_view(rendered.text).substr(byte_begin, offset - byte_begin), {},
            literal_spans_between(rendered.literal_spans, byte_begin, offset));
        if (interval.size() > encoded.input_ids.size() - token_begin ||
            !std::equal(interval.begin(), interval.end(),
                        encoded.input_ids.begin() + static_cast<std::ptrdiff_t>(token_begin))) {
            throw std::logic_error("turn closure is not an exact token prefix");
        }
        byte_begin = offset;
        token_begin += interval.size();
        if (token_begin == 0) {
            throw std::logic_error("turn closure is not an exact token prefix");
        }
        if (token_begin > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("turn closure token frontier exceeds uint32");
        }
        const auto frontier = static_cast<std::uint32_t>(token_begin);
        if (frontier < encoded.input_ids.size()) {
            encoded.turn_closure_frontiers.push_back(frontier);
        }
    }
}

} // namespace

std::string PreprocessStats::summary() const {
    std::ostringstream out;
    out << "media=" << media_items << " patches=" << raw_patches
        << " vision_tokens=" << vision_tokens << " attention_pairs=" << attention_pairs
        << " prompt_tokens=" << prompt_tokens << " patch_bytes=" << patch_bytes;
    return out.str();
}

std::span<const std::int32_t> ProcessedInput::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != input_ids.size() * 3) {
        throw std::out_of_range("invalid processed position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * input_ids.size(), input_ids.size());
}

std::optional<std::size_t> checkpoint_prefix_tokens(const Tokenizer& tokenizer,
                                                    std::string_view text, std::size_t offset,
                                                    std::span<const ByteSpan> literal_spans,
                                                    const EncodedText& encoded) {
    if (encoded.prefix_tokens && *encoded.prefix_tokens != 0 &&
        *encoded.prefix_tokens <= encoded.ids.size()) {
        return *encoded.prefix_tokens;
    }
    const std::vector<int> prefix = tokenizer.encode(
        text.substr(0, offset), {}, literal_spans_between(literal_spans, 0, offset));
    if (prefix.empty() || prefix.size() > encoded.ids.size() ||
        !std::equal(prefix.begin(), prefix.end(), encoded.ids.begin())) {
        return std::nullopt;
    }
    return prefix.size();
}

void set_system_prompt_frontier(EncodedChat& encoded, const Tokenizer& tokenizer,
                                const RenderedChat& rendered) {
    if (!rendered.system_prompt_end) { return; }
    const auto end = *rendered.system_prompt_end;
    if (end == 0 || end > rendered.text.size()) { return; }
    const auto prefix = tokenizer.encode(std::string_view(rendered.text).substr(0, end), {},
                                         literal_spans_between(rendered.literal_spans, 0, end));
    if (prefix.empty() || prefix.size() >= encoded.input_ids.size() ||
        prefix.size() > std::numeric_limits<std::uint32_t>::max() ||
        !std::equal(prefix.begin(), prefix.end(), encoded.input_ids.begin())) {
        return;
    }
    encoded.system_prompt_frontier = static_cast<std::uint32_t>(prefix.size());
}

EncodedChat encode_rendered_chat(const Tokenizer& tokenizer, const RenderedChat& rendered) {
    EncodedChat encoded;
    if (!rendered.rewrite_checkpoint) {
        encoded.input_ids = tokenizer.encode(rendered.text, {}, rendered.literal_spans);
        append_turn_closure_frontiers(encoded, tokenizer, rendered);
        set_system_prompt_frontier(encoded, tokenizer, rendered);
        return encoded;
    }
    if (rendered.rewrite_checkpoint->offset > rendered.text.size()) {
        throw std::logic_error("rewrite checkpoint byte offset exceeds rendered chat");
    }
    EncodedText tokens = tokenizer.encode(rendered.text, rendered.rewrite_checkpoint->offset, {},
                                          rendered.literal_spans);
    const std::optional<std::size_t> prefix =
        checkpoint_prefix_tokens(tokenizer, rendered.text, rendered.rewrite_checkpoint->offset,
                                 rendered.literal_spans, tokens);
    if (!prefix) { throw std::logic_error("rewrite checkpoint is not an exact token prefix"); }
    if (*prefix > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("rewrite checkpoint token frontier exceeds uint32");
    }
    const auto frontier        = static_cast<std::uint32_t>(*prefix);
    encoded.input_ids          = std::move(tokens.ids);
    encoded.rewrite_checkpoint = RewriteCheckpointSpec{
        .kind              = rendered.rewrite_checkpoint->kind,
        .frontier          = frontier,
        .generation_opener = rendered.rewrite_checkpoint->generation_opener,
    };
    append_turn_closure_frontiers(encoded, tokenizer, rendered);
    set_system_prompt_frontier(encoded, tokenizer, rendered);
    return encoded;
}

Processor::Processor(const Tokenizer& tokenizer, const CompiledChatTemplate& chat_template,
                     ProcessorOptions options)
    : tokenizer_(tokenizer), chat_template_(chat_template), options_(options) {
    if (options_.max_media_items == 0 || options_.max_media_bytes == 0 ||
        options_.max_decoded_pixels == 0 || options_.max_decoded_video_pixels == 0 ||
        options_.image_min_pixels == 0 || options_.image_max_pixels < options_.image_min_pixels ||
        options_.video_min_pixels == 0 || options_.video_max_pixels < options_.video_min_pixels ||
        !(options_.video_fps > 0.0) || options_.video_min_frames <= 0 ||
        options_.video_max_frames < options_.video_min_frames ||
        options_.max_video_source_frames < options_.video_max_frames ||
        !(options_.max_video_duration_seconds > 0.0)) {
        throw std::invalid_argument("processor budgets must be positive");
    }
    validate_special_token(tokenizer_, kImagePad, kImageToken);
    validate_special_token(tokenizer_, kVideoPad, kVideoToken);
}

ProcessedInput Processor::process(const std::vector<ChatMessage>& messages,
                                  const ChatRenderOptions& render_options) const {
    const std::vector<const ChatPart*> parts = media_parts(messages);
    if (parts.size() > options_.max_media_items) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "media item count exceeds processor budget");
    }
    RenderedChat rendered = chat_template_.render(messages, render_options);
    const media::decode::Policy policy{
        .max_bytes                  = options_.max_media_bytes,
        .max_decoded_pixels         = options_.max_decoded_pixels,
        .max_decoded_video_pixels   = options_.max_decoded_video_pixels,
        .max_video_source_frames    = options_.max_video_source_frames,
        .max_video_duration_seconds = options_.max_video_duration_seconds,
    };
    ProcessedInput output;
    std::vector<VisionItem> items;
    items.reserve(parts.size());
    PreprocessStats stats;
    stats.media_items = parts.size();
    for (const ChatPart* part : parts) {
        Prepared media;
        try {
            media = part->kind == ChatPartKind::Image
                        ? prepare_image(*part, options_, policy, stats)
                        : prepare_video(*part, options_, policy, stats);
        } catch (const media::decode::Error& error) {
            if (error.kind() == media::decode::ErrorKind::BudgetExceeded) {
                throw ProcessorError(ProcessorErrorKind::BudgetExceeded, error.what());
            }
            throw;
        }
        media.item.content_digest = sha256(part->media.bytes);
        if (media.patches.size() % kPatchFeatures != 0) {
            throw std::logic_error("preprocessed patch buffer is not row aligned");
        }
        media.item.patch_begin = output.patches.size() / kPatchFeatures;
        media.item.patch_count = media.patches.size() / kPatchFeatures;
        output.patches.insert(output.patches.end(), std::make_move_iterator(media.patches.begin()),
                              std::make_move_iterator(media.patches.end()));
        items.push_back(std::move(media.item));
    }
    if (output.patches.size() / kPatchFeatures != stats.raw_patches) {
        throw std::logic_error("preprocessed patch count does not match processor budget");
    }

    rendered                      = expand_placeholders(std::move(rendered), items);
    EncodedChat encoded           = encode_rendered_chat(tokenizer_, rendered);
    output.input_ids              = std::move(encoded.input_ids);
    output.rewrite_checkpoint     = encoded.rewrite_checkpoint;
    output.turn_closure_frontiers = std::move(encoded.turn_closure_frontiers);
    output.system_prompt_frontier = encoded.system_prompt_frontier;
    output.token_types.resize(output.input_ids.size(), 0);
    for (std::size_t i = 0; i < output.input_ids.size(); ++i) {
        if (output.input_ids[i] == kImageToken) {
            output.token_types[i] = static_cast<std::uint8_t>(Modality::Image);
        } else if (output.input_ids[i] == kVideoToken) {
            output.token_types[i] = static_cast<std::uint8_t>(Modality::Video);
        }
    }
    stats.prompt_tokens = output.input_ids.size();
    enforce_media_resource_limits(stats, options_);

    output.vision_items = std::move(items);
    stats.patch_bytes   = output.patches.size() * sizeof(float);
    output.stats        = stats;
    assign_positions(output);
    return output;
}

} // namespace ninfer::targets::qwen3_6::frontend_internal
