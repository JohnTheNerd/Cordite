#include "service.hpp"
#include <boost/asio/ip/tcp.hpp>
#ifndef _WIN32
#include <boost/asio/local/datagram_protocol.hpp>
#include <poll.h>
#endif
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/http.hpp>
#include <csignal>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <utility>
namespace cordite {
namespace {
namespace http = boost::beast::http;
using boost::asio::ip::tcp;
volatile std::sig_atomic_t halted;
void shutdown_signal(int) {
    halted = 1;
}
void notify_ready(boost::asio::io_context &io) {
#ifdef _WIN32
    (void)io;
#else
    const char *path = std::getenv("NOTIFY_SOCKET");
    if (!path || !*path)
        return;
    std::string address(path);
    if (address.front() == '@')
        address.front() = '\0'; // Linux abstract socket.
    using Datagram = boost::asio::local::datagram_protocol;
    Datagram::socket socket(io, Datagram{});
    socket.send_to(boost::asio::buffer("READY=1", 7), Datagram::endpoint(address));
#endif
}
// Only the server control thread formats journal entries. It sees aggregate
// counters, never a request, token sequence, client identifier or exception.
struct Activity {
    uint64_t finished, errors, limited, cancelled, prefill, decode, prefill_ns, decode_ns, cached;
    uint64_t first, ttft, rounds, proposed, accepted, hits, misses, replayed;
    uint64_t cache_hits, cache_misses, cache_bypasses;
    explicit Activity(const Stats &s)
        : finished(s.finished), errors(s.errors), limited(s.limited), cancelled(s.cancelled), prefill(s.prefilled),
          decode(s.decoded), prefill_ns(s.prefill_ns), decode_ns(s.decode_ns), cached(s.cached),
          first(s.first_tokens), ttft(s.ttft_ns), rounds(s.rounds), proposed(s.proposed),
          accepted(s.accepted), hits(s.host_hits), misses(s.host_misses), replayed(s.replayed),
          cache_hits(s.cache_hits), cache_misses(s.cache_misses), cache_bypasses(s.cache_bypasses) {}
    void report(Stats &s) {
        Activity now(s);
        int active = s.active, waiting = s.waiting;
        auto speed = [](uint64_t tokens, uint64_t ns) { return ns ? tokens * 1e9 / ns : 0.; };
        double input_rate = speed(now.prefill - prefill, now.prefill_ns - prefill_ns);
        double output_rate = speed(now.decode - decode, now.decode_ns - decode_ns);
        s.prefill_tps = uint64_t(input_rate + .5);
        s.decode_tps = uint64_t(output_rate + .5);
        if (!active && !waiting && now.finished == finished && now.prefill == prefill &&
            now.decode == decode && now.errors == errors && now.cancelled == cancelled)
            return;
        std::ostringstream line;
        line << std::fixed << std::setprecision(1) << "Inference active=" << active
             << " queued=" << waiting << " paused=" << s.paused.load() << " finished=" << now.finished - finished
             << " prefill=" << input_rate
             << " tok/s decode=" << output_rate
             << " tok/s prefilled=" << now.prefill - prefill << " decoded=" << now.decode - decode;
        // Cache lookups happen once at admission. Decode-only intervals
        // have no cache result to report, even for a fully cached prompt.
        if (now.cached != cached || now.cache_hits != cache_hits || now.cache_misses != cache_misses ||
            now.cache_bypasses != cache_bypasses)
            line << " cached=" << now.cached - cached << " prefix_hits=" << now.cache_hits - cache_hits
                 << " prefix_misses=" << now.cache_misses - cache_misses
                 << " prefix_bypasses=" << now.cache_bypasses - cache_bypasses;
        if (now.replayed > replayed)
            line << " replayed=" << now.replayed - replayed;
        if (now.first > first)
            line << " mean_ttft_ms=" << (now.ttft - ttft) / 1e6 / (now.first - first);
        if (now.rounds > rounds)
            line << std::setprecision(2) << " mtp_depth=" << double(now.proposed - proposed) / (now.rounds - rounds)
                 << " tokens/round=" << 1. + double(now.accepted - accepted) / (now.rounds - rounds);
        auto accesses = now.hits - hits + now.misses - misses;
        if (accesses)
            line << " engram_ram_hit=" << 100. * (now.hits - hits) / accesses << "%";
        line << " length_limited=" << now.limited - limited << " cancelled=" << now.cancelled - cancelled << " errors=" << now.errors - errors;
        std::cerr << line.str() << '\n';
        *this = now;
    }
};
struct Connection : Sink {
    tcp::socket &socket;
    bool streaming = false;
    explicit Connection(tcp::socket &socket) : socket(socket) {}
    bool disconnected() override {
#ifdef _WIN32
        WSAPOLLFD p{socket.native_handle(), POLLRDNORM, 0};
        if (halted || WSAPoll(&p, 1, 0) < 0 || (p.revents & (POLLHUP | POLLERR | POLLNVAL)))
            return true;
        char byte;
        return (p.revents & POLLRDNORM) && recv(p.fd, &byte, 1, MSG_PEEK) <= 0;
#else
        pollfd p{socket.native_handle(), POLLRDHUP, 0};
        return halted || (poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL)));
#endif
    }
    void write(std::string_view s) {
        while (!s.empty()) {
#ifdef _WIN32
            auto n = ::send(socket.native_handle(), s.data(), int(std::min<size_t>(s.size(), INT_MAX)), 0);
#else
            auto n = ::send(socket.native_handle(), s.data(), s.size(), MSG_NOSIGNAL);
#endif
            require(n > 0, "Disconnected");
            s.remove_prefix(n);
        }
    }
    void begin() override {
        streaming = true;
        write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: "
              "no-store\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n");
    }
    void send(const std::string &event, const std::string &data) override {
        write((event.empty() ? "" : "event: " + event + "\n") + "data: " + data + "\n\n");
    }
    void reply(http::status status, std::string body, bool plain = false) {
        http::response<http::string_body> r{status, 11};
        r.set(http::field::content_type, plain ? "text/plain; version=0.0.4" : "application/json");
        r.set(http::field::cache_control, "no-store");
        r.keep_alive(false);
        r.body() = std::move(body);
        r.prepare_payload();
        http::write(socket, r);
    }
    void error(const char *code, const char *message) noexcept {
        try {
            // Third-party exceptions can contain request text. Only use fixed messages.
            Json detail = {{"type", "invalid_request_error"}, {"code", code}, {"message", message}};
            auto body = Json{{"error", detail}}.dump();
            if (streaming)
                send("error", body);
            else
                reply(http::status::bad_request, body);
        } catch (...) {
        }
    }
    RequestError::Kind stage = RequestError::http;
    void request_error(Api &api, RequestError::Kind kind) noexcept {
        api.request_errors[kind]++;
        const auto &detail = RequestError::details[kind];
        error(detail.code, detail.message);
    }
    void request(Api &api) {
#ifdef _WIN32
        DWORD wait = 15000;
#else
        timeval wait{15, 0};
#endif
        for (int opt : {SO_RCVTIMEO, SO_SNDTIMEO})
            setsockopt(socket.native_handle(), SOL_SOCKET, opt, reinterpret_cast<const char *>(&wait),
                       sizeof wait);
        socket.set_option(tcp::no_delay(true));
        boost::beast::flat_buffer buffer;
        http::request_parser<http::string_body> parser;
        parser.body_limit(16u << 20);
        http::read_header(socket, buffer, parser);
        auto &r = parser.get();
        auto &key = api.cfg.secret;
        if (!key.empty() && r["x-api-key"] != key && r[http::field::authorization] != "Bearer " + key)
            return reply(http::status::unauthorized, R"({"error":{"message":"Invalid API key"}})");
        auto path = std::string(r.target().substr(0, r.target().find('?')));
        bool get = r.method() == http::verb::get;
        if (!get && r.method() != http::verb::post)
            return reply(http::status::method_not_allowed, "{}");
        Json body = Json::object();
        nlohmann::ordered_json tools;
        if (!get) {
            if (r[http::field::expect] == "100-continue")
                write("HTTP/1.1 100 Continue\r\n\r\n");
            http::read(socket, buffer, parser);
            stage = RequestError::json;
            // Bound nesting before the request reaches recursive schema and message code.
            auto bounded = [](int depth, auto, auto &) {
                require(depth <= 64, "Too deeply nested");
                return true;
            };
            if (!r.body().empty()) {
                if (r.body().find("\"tools\"") != std::string::npos) {
                    auto input = nlohmann::ordered_json::parse(r.body(), bounded);
                    if (input.contains("tools")) {
                        tools = std::move(input.at("tools"));
                        input.erase("tools");
                    }
                    body = Json(input);
                } else
                    body = Json::parse(r.body(), bounded);
            }
            require(body.is_object(), "Expected object");
            std::string{}.swap(r.body());
        }
        stage = RequestError::generation;
        auto result = api.handle((get ? "GET " : "POST ") + path, std::move(body), *this,
                                 std::move(tools));
        if (streaming)
            return;
        if (result.is_null())
            return reply(http::status::not_found, "{}");
        if (result.is_string())
            return reply(http::status::ok, result.get<std::string>(), true);
        reply(http::status::ok, result.dump(-1, ' ', false, Json::error_handler_t::replace));
    }
};
} // namespace
int serve(const Settings &cfg, const Tokenizer &tok, Scheduler &scheduler, Vision *vision) {
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::signal(SIGINT, shutdown_signal);
    std::signal(SIGTERM, shutdown_signal);
    boost::asio::io_context io;
    tcp::acceptor acceptor(
        io, {boost::asio::ip::make_address(cfg.host), static_cast<unsigned short>(cfg.port)});
    acceptor.non_blocking(true);
    Activity activity(scheduler.stats);
    Api api{cfg, tok, scheduler, vision};
    std::mutex mutex;
    std::vector<std::jthread> workers;
    // Leave workers for health, cancellation and overload responses even
    // when every running and queued job holds an HTTP connection.
    for (int i = 0; i < 2 * cfg.slots + 4; i++)
        workers.emplace_back([&](std::stop_token stop) {
            while (!halted && !stop.stop_requested()) {
                tcp::socket socket(io);
                {
                    std::unique_lock lock(mutex);
                    if (halted || stop.stop_requested())
                        break;
#ifdef _WIN32
                    WSAPOLLFD p{acceptor.native_handle(), POLLRDNORM, 0};
                    if (WSAPoll(&p, 1, 100) <= 0)
#else
                    pollfd p{acceptor.native_handle(), POLLIN, 0};
                    if (poll(&p, 1, 100) <= 0)
#endif
                        continue;
                    boost::system::error_code ec;
                    acceptor.accept(socket, ec);
                    if (ec)
                        continue;
                }
                Connection conn(socket);
                try {
                    conn.request(api);
                } catch (const QueueFull &) {
                    try {
                        conn.reply(http::status::too_many_requests,
                                   R"({"error":{"type":"rate_limit_error","message":"Inference queue full"}})");
                    } catch (...) {
                    }
                } catch (const ToolError &error) {
                    conn.error(ToolError::codes[error.kind], ToolError::messages[error.kind]);
                } catch (const RequestError &error) {
                    // Already counted by Api::handle.
                    const auto &detail = RequestError::details[error.kind];
                    conn.error(detail.code, detail.message);
                } catch (const boost::system::system_error &error) {
                    conn.request_error(api, error.code() == http::error::header_limit
                                                ? RequestError::header_limit
                                            : error.code() == http::error::body_limit
                                                ? RequestError::body_limit
                                                : conn.stage);
                } catch (...) {
                    conn.request_error(api, conn.stage);
                }
            }
        });
    require(scheduler.stats.healthy, "Scheduler failed during startup");
    notify_ready(io);
    std::cerr << "Cordite ready on port " << cfg.port << "\n";
    auto last = Time::now();
    while (!halted && scheduler.stats.healthy) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        auto now = Time::now();
        // Flush short bursts promptly, with at most one line per second.
        bool drained = !scheduler.stats.active && scheduler.stats.finished != activity.finished;
        if (now - last >= std::chrono::seconds(drained ? 1 : 5)) {
            activity.report(scheduler.stats);
            last = now;
        }
    }
    const bool failed = !scheduler.stats.healthy;
    scheduler.stop();
    activity.report(scheduler.stats);
    workers.clear();
    return failed ? 1 : 0;
}
} // namespace cordite
