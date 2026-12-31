// Synthetic fixture only.
#include "service.hpp"
#include <iostream>
#include <toml++/toml.hpp>
using namespace cordite;
int main(int argc, char **argv) {
    require(argc == 2, "Expected config");
    auto dir = toml::parse_file(argv[1])["model"].value<std::string>().value();
    Catalog catalog(dir);
    auto vision = make_vision(catalog);
    std::string image(std::istreambuf_iterator<char>(std::cin), {});
    auto out = vision->encode(image);
    std::cout.write(static_cast<char *>(out.embeddings.get()), out.h * out.w * 4096);
}
