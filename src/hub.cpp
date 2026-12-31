#include "hub.hpp"
#include "model.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <curl/curl.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <openssl/evp.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace cordite::hub {
namespace {
constexpr uint64_t gib = 1ull << 30;

std::string env(const char *name) {
    auto value = std::getenv(name);
    return value ? value : "";
}

struct Lock {
#ifdef _WIN32
    HANDLE handle;
    explicit Lock(const fs::path &path) {
        handle = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL,
                             nullptr);
        require(handle != INVALID_HANDLE_VALUE, "Cannot lock Hub cache. Check permissions or retry later");
    }
    ~Lock() { CloseHandle(handle); }
#else
    int fd;
    explicit Lock(const fs::path &path) {
        fd = open(path.c_str(), O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_RDWR, 0600);
        require(fd >= 0, "Cannot open Hub cache lock");
        if (flock(fd, LOCK_EX | LOCK_NB)) {
            close(fd);
            throw std::runtime_error("Another download is in progress. Retry later");
        }
    }
    ~Lock() { close(fd); }
#endif
    Lock(const Lock &) = delete;
};

bool checksum(const fs::path &path, const Asset &file) {
    std::ifstream in(path, std::ios::binary);
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(in && ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "Cannot verify download");
    std::vector<char> buffer(1 << 20);
    while (in) {
        in.read(buffer.data(), buffer.size());
        require(EVP_DigestUpdate(ctx.get(), buffer.data(), size_t(in.gcount())) == 1, "SHA-256 update failed");
    }
    unsigned char digest[32];
    require(in.eof() && !in.bad() && EVP_DigestFinal_ex(ctx.get(), digest, nullptr) == 1,
            "Cannot read downloaded weights");
    std::string value;
    constexpr char hex[] = "0123456789abcdef";
    for (auto b : digest) {
        value += hex[b >> 4];
        value += hex[b & 15];
    }
    return value == file.sha256;
}

struct Writer {
    std::FILE *out;
    uint64_t remaining;
    static size_t write(char *buf, size_t size, size_t n, void *ctx) {
        auto &w = *static_cast<Writer *>(ctx);
        size_t bytes = size * n;
        if (bytes > w.remaining)
            return 0;
        auto written = std::fwrite(buf, 1, bytes, w.out);
        w.remaining -= written;
        return written;
    }
};

struct Entry {
    fs::path blob, link, partial, lock;
    const Asset &file;

    Entry(const fs::path &root, const fs::path &locks, const Asset &f) : file(f) {
        std::string key = f.git_id ? f.git_id : f.sha256;
        blob = root / "blobs" / key;
        link = root / "snapshots" / revision / f.name;
        partial = root / "blobs" / (key + ".cordite-part");
        lock = locks / (key + ".lock");
    }

    uint64_t missing() const {
        require(!fs::is_symlink(blob) && !fs::is_symlink(partial), "Invalid Hub blob link");
        if (fs::is_symlink(link))
            require((link.parent_path() / fs::read_symlink(link)).lexically_normal() == blob,
                    "Unexpected Hub snapshot link");
        for (auto &p : {link, blob})
            if (fs::exists(p)) {
                require(fs::is_regular_file(p) && fs::file_size(p) == file.size,
                        "Wrong size for cached " + std::string(file.name) + ". Repair the Hub cache");
                return 0;
            }
        if (!fs::exists(partial))
            return file.size;
        require(fs::is_regular_file(partial) && fs::file_size(partial) <= file.size &&
                    fs::hard_link_count(partial) == 1, "Invalid partial download");
        return file.size - fs::file_size(partial);
    }

    void ensure(const Fetch &fetch) const {
        if (fs::exists(link))
            return;
        Lock guard(lock);
        auto left = missing();
        if (fs::exists(link))
            return;
        if (left) {
            require(fs::space(blob.parent_path()).available >= left + gib, "Hub cache space changed");
            std::cerr << "Downloading " << file.name << " (" << left << " bytes remaining)\n";
            if (left == file.size && fs::exists(partial))
                fs::remove(partial);
            fetch(file, partial, file.size - left);
        }
        if (!fs::exists(blob)) {
            require(fs::file_size(partial) == file.size, "Short download. Run Cordite again to resume");
            if (!checksum(partial, file)) {
                fs::remove(partial);
                throw std::runtime_error("SHA-256 mismatch for " + std::string(file.name));
            }
            fs::rename(partial, blob);
        }
        if (!fs::is_symlink(link)) {
            std::error_code ec;
            fs::create_symlink(fs::path("../..") / "blobs" / blob.filename(), link, ec);
            if (ec)
                fs::create_hard_link(blob, link);
        }
    }
};
} // namespace

fs::path cache_dir() {
    for (auto name : {"HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"})
        if (!env(name).empty())
            return env(name);
    if (!env("HF_HOME").empty())
        return fs::path(env("HF_HOME")) / "hub";
    if (!env("XDG_CACHE_HOME").empty())
        return fs::path(env("XDG_CACHE_HOME")) / "huggingface/hub";
#ifdef _WIN32
    auto home = env("USERPROFILE");
#else
    auto home = env("HOME");
#endif
    require(!home.empty(), "Set HF_HUB_CACHE to a writable directory");
    return fs::path(home) / ".cache/huggingface/hub";
}

void download(const Asset &file, const fs::path &partial, uint64_t offset) {
    static const auto init = curl_global_init(CURL_GLOBAL_DEFAULT);
    require(init == CURLE_OK, "Cannot initialize HTTPS");
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> c(curl_easy_init(), curl_easy_cleanup);
    require(bool(c), "Cannot create HTTPS client");
    auto set = [&](auto key, auto value) {
        require(curl_easy_setopt(c.get(), key, value) == CURLE_OK, "Invalid download option");
    };
    auto url = std::string("https://huggingface.co/") + repo + "/resolve/" + revision + "/" + file.name;
    set(CURLOPT_URL, url.c_str());
    set(CURLOPT_PROTOCOLS_STR, "https");
    set(CURLOPT_REDIR_PROTOCOLS_STR, "https");
    set(CURLOPT_FOLLOWLOCATION, 1L);
    set(CURLOPT_MAXREDIRS, 6L);
    set(CURLOPT_FAILONERROR, 1L);
    set(CURLOPT_CONNECTTIMEOUT, 30L);
    set(CURLOPT_LOW_SPEED_LIMIT, 1L);
    set(CURLOPT_LOW_SPEED_TIME, 120L);
    set(CURLOPT_NOSIGNAL, 1L);
    set(CURLOPT_USERAGENT, "Cordite/1.0");
    if (offset)
        set(CURLOPT_RESUME_FROM_LARGE, curl_off_t(offset));
    auto close = [](std::FILE *out) { std::fclose(out); };
#ifdef _WIN32
    auto handle = _wfopen(partial.c_str(), offset ? L"ab" : L"wbx");
#else
    auto flags = offset ? O_APPEND : O_CREAT | O_EXCL;
    int fd = open(partial.c_str(), O_WRONLY | O_NOFOLLOW | O_CLOEXEC | flags, 0600);
    auto handle = fd < 0 ? nullptr : fdopen(fd, offset ? "ab" : "wb");
    if (fd >= 0 && !handle)
        ::close(fd);
#endif
    std::unique_ptr<std::FILE, decltype(close)> output(handle, close);
    require(bool(output), "Cannot create file in Hub cache");
    Writer writer{output.get(), file.size - offset};
    set(CURLOPT_WRITEFUNCTION, Writer::write);
    set(CURLOPT_WRITEDATA, &writer);
    auto result = curl_easy_perform(c.get());
    long status = 0;
    curl_easy_getinfo(c.get(), CURLINFO_RESPONSE_CODE, &status);
    require(std::fclose(output.release()) == 0, "Cannot flush Hub cache file");
    require(result == CURLE_OK && status == (offset ? 206 : 200),
            "Download failed for " + std::string(file.name) + " (HTTP " + std::to_string(status) +
                ", " + curl_easy_strerror(result) + "). Retry to resume or use serve --model DIR");
}

fs::path resolve(const fs::path &cache, bool plan, bool offline, std::span<const Asset> files,
                 const Fetch &fetch) {
    auto path = fs::weakly_canonical(fs::absolute(cache));
    auto existing = path;
    while (!fs::exists(existing) && existing.has_parent_path() && existing != existing.parent_path())
        existing = existing.parent_path();
    std::string id = std::string("models--") + repo;
    id.replace(id.find('/'), 1, "--");
    auto root = path / id, locks = path / ".locks" / id;
    auto folder = root / "snapshots" / revision;
    std::cerr << "Model: https://huggingface.co/" << repo << "/tree/" << revision
              << "\nCache: " << path << "\n";
    uint64_t needed = 0;
    std::set<fs::path> pending;
    bool ready = true;
    for (auto &f : files) {
        Entry e(root, locks, f);
        auto bytes = e.missing();
        if (bytes && pending.insert(e.blob).second)
            needed += bytes;
        ready &= fs::exists(e.link);
    }
    if (ready) {
        std::cerr << "Using cached model.\n";
        return folder;
    }
    auto blobs = root / "blobs";
    auto free = fs::space(fs::exists(blobs) ? blobs : existing).available;
    std::cerr << "Missing: " << double(needed) / gib << " GiB. Free: " << double(free) / gib << " GiB.\n";
    require(!needed || needed + gib <= free, "Insufficient space for missing files plus 1 GiB. Set HF_HUB_CACHE");
    if (plan)
        return folder;
    require(!needed || !offline, "Hub cache incomplete and HF_HUB_OFFLINE enabled");
    for (auto &dir : {folder, locks, root / "blobs"})
        fs::create_directories(dir);
    for (auto &f : files)
        Entry(root, locks, f).ensure(fetch);
    return folder;
}
} // namespace cordite::hub
