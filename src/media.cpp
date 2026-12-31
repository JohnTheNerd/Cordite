#include "service.hpp"
#include <algorithm>
#ifdef _WIN32
#include <winsock2.h>
#else
#include <arpa/inet.h>
#endif
#include <cmath>
#include <fstream>
#include <curl/curl.h>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/base64.h>
#include <libswscale/swscale.h>
}
namespace cordite {
namespace {
constexpr size_t max_bytes = 10u << 20;
using Str = std::string;
void init() {
    static const bool once = [] {
        av_log_set_level(AV_LOG_QUIET);
        return curl_global_init(CURL_GLOBAL_DEFAULT) == CURLE_OK;
    }();
    require(once, "HTTP initialization failed");
}
size_t collect(char *data, size_t size, size_t n, void *ctx) noexcept {
    auto &out = *static_cast<Str *>(ctx);
    if (size * n > max_bytes - out.size())
        return 0;
    try {
        out.append(data, size * n);
        return size * n;
    } catch (...) {
        return 0;
    }
}
// Inspect the actual destination selected by libcurl, including after DNS lookup.
curl_socket_t open_socket(void *ctx, curlsocktype purpose, curl_sockaddr *a) {
    if (purpose != CURLSOCKTYPE_IPCXN || a->family != AF_INET)
        return CURL_SOCKET_BAD;
    if (!*static_cast<bool *>(ctx)) {
        uint32_t ip = ntohl(reinterpret_cast<sockaddr_in *>(&a->addr)->sin_addr.s_addr);
        unsigned x = ip >> 24, y = ip >> 16 & 255, z = ip >> 8 & 255;
        if (x == 0 || x == 10 || x == 127 || x >= 224 || (x == 100 && y >= 64 && y <= 127) ||
            (x == 169 && y == 254) || (x == 172 && y >= 16 && y < 32) ||
            (x == 192 && (y == 168 || (y == 0 && (z == 0 || z == 2)) || (y == 88 && z == 99))) ||
            (x == 198 && (y == 18 || y == 19 || (y == 51 && z == 100))) ||
            (x == 203 && y == 0 && z == 113))
            return CURL_SOCKET_BAD;
    }
#ifdef _WIN32
    return WSASocketW(a->family, a->socktype, a->protocol, nullptr, 0,
                      WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
#else
    return socket(a->family, a->socktype | SOCK_CLOEXEC, a->protocol);
#endif
}
Str fetch(const Str &url, bool local, curl_slist *headers = nullptr) {
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> c(curl_easy_init(), curl_easy_cleanup);
    require(bool(c), "No HTTP client");
    auto set = [&](auto option, auto value) {
        require(curl_easy_setopt(c.get(), option, value) == CURLE_OK, "Invalid HTTP option");
    };
    Str out;
    set(CURLOPT_URL, url.c_str());
    set(CURLOPT_PROTOCOLS_STR, local ? "http,https" : "https");
    set(CURLOPT_FOLLOWLOCATION, 0L);
    set(CURLOPT_PROXY, "");
    set(CURLOPT_DISALLOW_USERNAME_IN_URL, 1L);
    set(CURLOPT_NOSIGNAL, 1L);
    set(CURLOPT_TIMEOUT, 12L);
    set(CURLOPT_CONNECTTIMEOUT, 4L);
    set(CURLOPT_IPRESOLVE, long(CURL_IPRESOLVE_V4));
    set(CURLOPT_OPENSOCKETFUNCTION, open_socket);
    set(CURLOPT_OPENSOCKETDATA, &local);
    set(CURLOPT_WRITEFUNCTION, collect);
    set(CURLOPT_WRITEDATA, &out);
    if (headers)
        set(CURLOPT_HTTPHEADER, headers);
    require(curl_easy_perform(c.get()) == CURLE_OK, "Fetch failed");
    long status = 0;
    curl_easy_getinfo(c.get(), CURLINFO_RESPONSE_CODE, &status);
    require(status == 200, "Fetch failed");
    return out;
}
} // namespace
Str image_data(const Str &url, const Settings &cfg) {
    init();
    if (url.starts_with("data:")) {
        auto cut = url.find(',');
        auto mime = url.substr(0, cut);
        require(cut != Str::npos &&
                    (mime == "data:image/png;base64" || mime == "data:image/jpeg;base64" ||
                     mime == "data:image/webp;base64"),
                "Invalid inline image");
        Str b64 = url.substr(cut + 1);
        require(!b64.empty() && b64.size() % 4 == 0 && b64.size() / 4 * 3 <= max_bytes &&
                    b64.find_first_not_of(
                        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/=") ==
                        Str::npos &&
                    b64.find('=') >= b64.size() - (b64.ends_with("==") ? 2 : 1),
                "Invalid image data");
        Str bytes(b64.size() / 4 * 3, '\0');
        int n = av_base64_decode(reinterpret_cast<uint8_t *>(bytes.data()), b64.c_str(), bytes.size());
        require(n > 0, "Invalid base64");
        bytes.resize(n);
        return bytes;
    }
    require(url.size() <= 8192 && url.find('\0') == Str::npos, "Invalid URL");
    std::unique_ptr<CURLU, decltype(&curl_url_cleanup)> u(curl_url(), curl_url_cleanup);
    require(u && curl_url_set(u.get(), CURLUPART_URL, url.c_str(), CURLU_DISALLOW_USER) == CURLUE_OK,
            "Invalid URL");
    char *host = nullptr;
    require(curl_url_get(u.get(), CURLUPART_HOST, &host, 0) == CURLUE_OK, "Missing host");
    bool local =
        std::find(cfg.image_hosts.begin(), cfg.image_hosts.end(), host) != cfg.image_hosts.end();
    curl_free(host);
    require(local || cfg.remote_images, "Remote images disabled");
    return fetch(url, local);
}
Json brave_search(const Str &query) {
    require(!query.empty() && query.size() <= 1024, "Invalid query");
    init();
    // Only access the provider credential on an explicit built-in lookup.
    Str key;
    if (auto path = std::getenv("BRAVE_SEARCH_KEY_FILE"); path && *path) {
        std::ifstream file(path);
        require(bool(std::getline(file, key)), "Search unavailable");
        if (!key.empty() && key.back() == '\r')
            key.pop_back();
    } else if (auto value = std::getenv("BRAVE_SEARCH_API_KEY"))
        key = value;
    require(!key.empty() && key.find_first_of("\r\n") == Str::npos, "Search unavailable");
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(
        curl_slist_append(nullptr, (Str("X-Subscription-Token: ") + key).c_str()), curl_slist_free_all);
    std::unique_ptr<char, decltype(&curl_free)> q(curl_easy_escape(nullptr, query.data(), query.size()),
                                                  curl_free);
    require(headers && q, "Search setup failed");
    auto result =
        Json::parse(fetch(Str("https://api.search.brave.com/res/v1/web/search?count=5&q=") + q.get(),
                          false, headers.get()));
    auto out = Json::array();
    for (auto &entry : result.at("web").at("results")) {
        out.push_back({{"title", entry.at("title")},
                       {"url", entry.at("url")},
                       {"description", entry.value("description", "")}});
        if (out.size() >= 5)
            break;
    }
    return out;
}
Pixels decode_image(const Str &data) {
    init();
    AVCodecID codec = AV_CODEC_ID_NONE;
    if (data.starts_with("\x89PNG\r\n\x1a\n"))
        codec = AV_CODEC_ID_PNG;
    if (data.starts_with("\xff\xd8\xff"))
        codec = AV_CODEC_ID_MJPEG;
    if (data.starts_with("RIFF") && data.size() > 12 && data.substr(8, 4) == "WEBP")
        codec = AV_CODEC_ID_WEBP;
    auto decoder = avcodec_find_decoder(codec);
    require(decoder && data.size() <= max_bytes, "Unsupported image");
    auto free_codec = [](AVCodecContext *c) { avcodec_free_context(&c); };
    auto free_frame = [](AVFrame *f) { av_frame_free(&f); };
    auto free_packet = [](AVPacket *p) { av_packet_free(&p); };
    std::unique_ptr<AVCodecContext, decltype(free_codec)> ctx(avcodec_alloc_context3(decoder));
    std::unique_ptr<AVFrame, decltype(free_frame)> f(av_frame_alloc());
    std::unique_ptr<AVPacket, decltype(free_packet)> pkt(av_packet_alloc());
    require(ctx && f && pkt, "Image allocation failed");
    ctx->max_pixels = 16777216;
    ctx->thread_count = 1;
    require(avcodec_open2(ctx.get(), decoder, nullptr) >= 0 &&
                av_new_packet(pkt.get(), data.size()) == 0,
            "Decoder setup failed");
    std::copy(data.begin(), data.end(), pkt->data);
    require(avcodec_send_packet(ctx.get(), pkt.get()) == 0 &&
                avcodec_receive_frame(ctx.get(), f.get()) == 0,
            "Image decoding failed");
    int h = f->height, w = f->width;
    require(h > 0 && w > 0 && std::max(h, w) <= 200 * std::min(h, w), "Invalid image dimensions");
    int H = std::max(1, int(std::nearbyint(h / 32.))), W = std::max(1, int(std::nearbyint(w / 32.)));
    if (H * W > 256 || H * W < 64) {
        bool down = H * W > 256;
        double scale = std::sqrt((down ? 256. : 64.) / double(h * w));
        auto dim = [&](int x) {
            return std::max(1, int(down ? std::floor(x * scale) : std::ceil(x * scale)));
        };
        H = dim(h);
        W = dim(w);
    }
    require(H * W <= 256, "Image exceeds patch budget");
    H *= 32;
    W *= 32;
    std::unique_ptr<SwsContext, decltype(&sws_freeContext)> conv(
        sws_getContext(w, h, AVPixelFormat(f->format), W, H, AV_PIX_FMT_RGB24, SWS_BICUBIC, nullptr,
                       nullptr, nullptr),
        sws_freeContext);
    Pixels result{H, W, std::vector<uint8_t>(H * W * 3 + 64)};
    uint8_t *dst[4] = {result.data.data()};
    int stride[4] = {W * 3};
    require(conv && sws_scale(conv.get(), f->data, f->linesize, 0, h, dst, stride) == H,
            "Image conversion failed");
    return result;
}
} // namespace cordite
