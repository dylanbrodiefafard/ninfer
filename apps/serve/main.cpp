#include "core/unrecoverable_failure.h"
#include "product/load_progress/load_progress.h"
#include "serve/console_log.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/request_log.h"
#include "serve/serve_options.h"

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace {

std::atomic<ninfer::serve::HttpServer*> g_server{nullptr};

void handle_signal(int) {
    ninfer::serve::HttpServer* server = g_server.load();
    if (server != nullptr) { server->stop(); }
}

// The server's end after a failure that it can neither report to its requests nor unwind from
// (ninfer::unrecoverable_failure), as when the kernel has stopped an expert helper's queues for
// good: EX_SOFTWARE of sysexits.h. A supervisor that restarts the server after a failure sees a
// status other than 0; one line in the log names the cause.
constexpr int kUnrecoverableExitStatus = 70;

// The Engine's thread may be blocked in a device runtime for good, so nothing is joined, saved or
// destroyed: open requests end with their connections, and chats not yet in a cache tier are lost.
// The line goes to stderr with one write and without the console log's lock, which a thread that
// will never run again may hold.
void exit_on_unrecoverable_failure(std::string_view message) noexcept {
    try {
        const std::string line =
            ninfer::serve::current_console_log_prefix(ninfer::serve::ConsoleLogLevel::Error) +
            "unrecoverable failure, exiting with status " +
            std::to_string(kUnrecoverableExitStatus) + ": " + std::string(message) + "\n";
        // Nothing can be done about a failed or short write.
        const ssize_t written = write(STDERR_FILENO, line.data(), line.size());
        static_cast<void>(written);
    } catch (...) { // NOLINT(bugprone-empty-catch): the exit below is what matters.
    }
    std::_Exit(kUnrecoverableExitStatus);
}

std::string format_bytes(std::size_t bytes) {
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * kMiB;
    std::ostringstream out;
    out << std::fixed << std::setprecision(2);
    if (static_cast<double>(bytes) >= kGiB) {
        out << static_cast<double>(bytes) / kGiB << " GiB";
    } else {
        out << static_cast<double>(bytes) / kMiB << " MiB";
    }
    return out.str();
}

} // namespace

int main(int argc, char** argv) {
    ninfer::set_unrecoverable_failure_handler(&exit_on_unrecoverable_failure);
    try {
        ninfer::serve::ServeOptions options = ninfer::serve::parse_serve_options(argc, argv);
        if (options.help_requested) {
            std::cout << ninfer::serve::serve_usage_text(argv[0]);
            return 0;
        }

        options.speculative = ninfer::product::resolve_speculative_startup(
            options.artifact_path, options.speculative_selection, options.speculative,
            options.expert_helper_pci);
        options.kv_cache = ninfer::product::resolve_kv_cache_startup(
            options.artifact_path, options.kv_cache_selection, options.kv_cache);
        options.prefill_chunk = ninfer::product::resolve_prefill_chunk_startup(
            options.artifact_path, options.prefill_chunk_selection, options.prefill_chunk);
        options.kv_idle_log_required = options.kv_idle_log_path.has_value();
        options.kv_idle_log_path     = ninfer::product::resolve_kv_idle_log_startup(
            options.artifact_path, options.kv_idle_log_path, options.request_log_jsonl);
        using Clock = std::chrono::steady_clock;
        ninfer::serve::HttpServer server(options);
        if (!server.bind()) {
            ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Error,
                                             "failed to bind " + options.host + ':' +
                                                 std::to_string(options.port));
            return 1;
        }

        if (options.sampling_overrides.p_less) {
            ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Warning,
                                             ninfer::kPLessSamplingIgnoredParamsWarning);
        }

        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, "loading model...");
        if (!options.generation_recovery) {
            ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Warning,
                                             "generation recovery disabled: no cycle exclusions or "
                                             "internal retries; tool grammar remains enabled");
        }
        auto load_progress_options        = ninfer::product::stderr_load_progress_options();
        load_progress_options.line_prefix = [] {
            return ninfer::serve::current_console_log_prefix(ninfer::serve::ConsoleLogLevel::Info);
        };
        ninfer::product::LoadProgressRenderer load_progress(std::cerr,
                                                            std::move(load_progress_options));
        const auto load_start = Clock::now();
        ninfer::serve::GenerationService service(options, load_progress.callback());
        server.attach(service);
        std::ostringstream loaded;
        loaded << "model loaded in "
               << std::chrono::duration<double>(Clock::now() - load_start).count() << " s";
        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, loaded.str());

        const ninfer::MemorySummary memory = service.memory_summary();
        std::ostringstream capacity;
        capacity << "KV capacity "
                 << (memory.kv_capacity_mode == ninfer::KvCapacityMode::Automatic ? "auto"
                                                                                  : "explicit")
                 << " resolved=" << memory.kv_capacity
                 << " tokens pages=" << memory.kv_capacity_page_groups << '/'
                 << memory.kv_capacity_max_page_groups
                 << " runtime=" << format_bytes(memory.runtime_reservation_bytes)
                 << " free-after-weights=" << format_bytes(memory.available_after_weights_bytes)
                 << " free-after-startup=" << format_bytes(memory.available_after_startup_bytes)
                 << " headroom=" << format_bytes(memory.kv_capacity_headroom_bytes)
                 << " slack=" << format_bytes(memory.planned_slack_bytes)
                 << " graphs=" << format_bytes(memory.cuda_graph_observed_bytes) << '/'
                 << format_bytes(memory.cuda_graph_allowance_bytes);
        if (memory.expert_cache_bytes != 0 || memory.expert_cache_flex_bytes != 0) {
            capacity << " expert-cache=" << format_bytes(memory.expert_cache_bytes)
                     << "+kv-lendable=" << format_bytes(memory.expert_cache_flex_bytes);
        }
        if (memory.expert_resident_bytes != 0 || memory.expert_tail_bytes != 0) {
            capacity << " experts-resident=" << format_bytes(memory.expert_resident_bytes)
                     << "+host-tail=" << format_bytes(memory.expert_tail_bytes);
        }
        if (memory.expert_helper) {
            const auto& helper = *memory.expert_helper;
            capacity << " helper-records=" << format_bytes(helper.record_bytes)
                     << " helper-aux=" << format_bytes(helper.nonrecord_device_bytes)
                     << " helper-reserve=" << format_bytes(helper.reserve_bytes)
                     << " helper-free-at-start=" << format_bytes(helper.free_at_start_bytes)
                     << " helper-cuda-panels=" << format_bytes(helper.cuda_device_bytes)
                     << " helper-mailbox-host=" << format_bytes(helper.mailbox_host_bytes);
        }
        capacity << " ckpt-pin=" << format_bytes(memory.checkpoint_image_host_bytes)
                 << " ckpt-heads=" << memory.checkpoint_image_pool_heads
                 << " kv-ram=" << ninfer::serve::format_kv_ram_occupancy(memory)
                 << " kv-disk=" << ninfer::serve::format_kv_disk_occupancy(memory);
        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, capacity.str());

        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, "warming up...");
        service.warmup();
        const ninfer::MemorySummary warmed = service.memory_summary();
        if (warmed.kv_ram_capacity_bytes != 0) {
            std::ostringstream ram;
            ram << "kv-ram=" << ninfer::serve::format_kv_ram_occupancy(warmed);
            ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, ram.str());
        }
        if (warmed.kv_disk_capacity_bytes != 0) {
            std::ostringstream disk;
            disk << "kv-disk=" << ninfer::serve::format_kv_disk_occupancy(warmed);
            ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, disk.str());
        }

        g_server.store(&server);
        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);

        std::ostringstream listening;
        listening << "listening on http://" << options.host << ':' << options.port
                  << " (model id: " << server.public_model_id()
                  << ", auth: " << (options.api_key.empty() ? "disabled" : "bearer") << ')';
        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Info, listening.str());

        const bool ok = server.listen();
        g_server.store(nullptr);
        if (!ok) {
            ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Error,
                                             "failed to bind " + options.host + ':' +
                                                 std::to_string(options.port));
            return 1;
        }
        return 0;
    } catch (const std::exception& exception) {
        ninfer::serve::write_console_log(ninfer::serve::ConsoleLogLevel::Error, exception.what());
        std::cerr << ninfer::serve::serve_usage_text(argv[0]);
        return 1;
    }
}
