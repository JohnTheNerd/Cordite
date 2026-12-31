#include "hub.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace cordite::hub;
namespace {
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("Hub test failed");
}
void fails(auto action, std::string_view expected) {
    try {
        action();
    } catch (const std::exception &e) {
        if (std::string_view(e.what()).find(expected) != std::string_view::npos)
            return;
        throw;
    }
    throw std::runtime_error("Expected error: " + std::string(expected));
}
struct Scratch {
    fs::path dir;
    Scratch() {
        auto pattern = (fs::temp_directory_path() / "cordite-hub-XXXXXX").string();
        check(mkdtemp(pattern.data()));
        dir = pattern;
    }
    ~Scratch() { fs::remove_all(dir); }
};
} // namespace

int main(int argc, char **argv) try {
    // Explicit opt-in smoke check for a small public file, never part of CTest.
    if (argc == 2) {
        auto file = std::span(assets).first(1);
        std::cout << resolve(argv[1], false, false, file) << '\n';
        return 0;
    }
    Scratch tmp;
    auto root = tmp.dir / "cache with spaces";
    unsetenv("HF_HUB_CACHE");
    unsetenv("HUGGINGFACE_HUB_CACHE");
    setenv("HF_HOME", tmp.dir.c_str(), 1);
    check(cache_dir() == tmp.dir / "hub");
    setenv("HF_HUB_CACHE", root.c_str(), 1);
    check(cache_dir() == root);
    constexpr auto digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    Asset files[] = {{"test", 3, digest}, {"duplicate", 3, digest}};
    int calls = 0;
    auto good = [&](const Asset &, const fs::path &path, uint64_t offset) {
        ++calls;
        check(offset == 1);
        std::ofstream(path, std::ios::app) << "bc";
    };
    auto dir = resolve(root, true, false, files, good);
    check(!fs::exists(root) && calls == 0 && dir.filename() == revision);
    fails([&] { resolve(root, false, true, files, good); }, "HF_HUB_OFFLINE");
    Asset large[] = {{"test", 3, digest}, {"too large", fs::space(tmp.dir).available, "large"}};
    fails([&] { resolve(root, false, false, large, good); }, "Insufficient space");
    check(!fs::exists(root) && calls == 0);
    auto corrupt = [](auto &, auto &p, auto) { std::ofstream(p) << "bad"; };
    fails([&] { resolve(root, false, false, files, corrupt); }, "SHA-256");
    auto part = [](auto &, auto &p, auto offset) {
        check(offset == 0);
        std::ofstream(p) << "a";
    };
    fails([&] { resolve(root, false, false, files, part); }, "Short download");
    check(resolve(root, false, false, files, good) == dir && calls == 1);
    check(fs::equivalent(dir / "test", dir / "duplicate"));
    fs::remove(dir / "test");
    check(resolve(root, false, true, files, good) == dir && fs::exists(dir / "test"));
    check(resolve(root, false, true, files, good) == dir && calls == 1);
    fs::remove(dir / "test");
    fs::create_symlink(tmp.dir / "foreign", dir / "test");
    fails([&] { resolve(root, false, false, files, good); }, "Unexpected Hub");
    fs::remove(dir / "test");
    std::ofstream(dir / "test") << "short";
    fails([&] { resolve(root, false, false, files, good); }, "Wrong size");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
