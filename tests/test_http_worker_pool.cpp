#include "serve/http_server.h"

#include <httplib.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// An accepted connection that never sends a request, like an idle keep-alive client or a
// generation request still streaming: it holds one worker until the server's read timeout.
class IdleConnection {
public:
    explicit IdleConnection(int port) : fd_(::socket(AF_INET, SOCK_STREAM, 0)) {
        sockaddr_in address{};
        address.sin_family      = AF_INET;
        address.sin_port        = htons(static_cast<std::uint16_t>(port));
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        connected_ = fd_ >= 0 && ::connect(fd_, reinterpret_cast<const sockaddr*>(&address),
                                           sizeof(address)) == 0;
    }

    IdleConnection(const IdleConnection&)            = delete;
    IdleConnection& operator=(const IdleConnection&) = delete;

    IdleConnection(IdleConnection&& other) noexcept : fd_(other.fd_), connected_(other.connected_) {
        other.fd_ = -1;
    }

    IdleConnection& operator=(IdleConnection&&) = delete;

    ~IdleConnection() {
        if (fd_ >= 0) { ::close(fd_); }
    }

    [[nodiscard]] bool connected() const noexcept { return connected_; }

private:
    int fd_         = -1;
    bool connected_ = false;
};

} // namespace

int main() {
    ninfer::serve::ServeOptions options;
    options.max_concurrency      = 2;
    options.max_pending_requests = 2;
    httplib::Server server;
    ninfer::serve::configure_worker_pool(server, options);
    // Idle connections hold their workers for this long; /health must not wait for them.
    server.set_read_timeout(std::chrono::seconds(10));
    server.Get("/health", [](const httplib::Request&, httplib::Response& response) {
        ninfer::serve::handle_health(true, response);
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) {
        std::cerr << "HTTP worker pool test could not bind a loopback port\n";
        return 1;
    }
    std::thread listener([&] { (void)server.listen_after_bind(); });
    server.wait_until_ready();

    // Every generation slot and one more idle keep-alive connection are taken.
    const std::size_t idle_connections =
        std::size_t{options.max_concurrency} + options.max_pending_requests + 1;
    std::vector<IdleConnection> held;
    held.reserve(idle_connections);
    for (std::size_t i = 0; i < idle_connections; ++i) { held.emplace_back(port); }
    int failures = 0;
    for (const auto& connection : held) {
        failures += check(connection.connected(), "idle fixture connection failed");
    }
    // Let the listener hand every idle connection to a worker before probing.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(std::chrono::seconds(2));
    client.set_read_timeout(std::chrono::seconds(2));
    const auto started  = std::chrono::steady_clock::now();
    const auto response = client.Get("/health");
    const auto elapsed  = std::chrono::steady_clock::now() - started;
    failures += check(response && response->status == 200 && elapsed < std::chrono::seconds(2),
                      "/health waited behind connections that held every HTTP worker");

    held.clear();
    server.stop();
    listener.join();
    return failures == 0 ? 0 : 1;
}
