// Offline teacher forcing on synthetic and public benchmark fixtures.
#include "model.hpp"
#include "scheduler.hpp"
#include <algorithm>
#include <iostream>
#include <toml++/toml.hpp>
#include <unistd.h>
using namespace cordite;
#ifdef CORDITE_LAYER_TEST
#include "chat.hpp"
#include <cmath>
int main(int argc, char **argv) try {
    require(argc == 3 && !isatty(STDOUT_FILENO), "Use the offline layer test");
    auto cfg = toml::parse_file(argv[1]);
    auto path = cfg["model"].value<std::string>().value();
    std::string mode(argv[2]);
    if (mode == "--encode") {
        Tokenizer tok(path);
        auto requests = nlohmann::ordered_json::parse(std::cin);
        for (const auto &request : requests) {
            auto tokens = Chat(tok, request.at("effort")).render(request.at("messages"),
                                                                 request.at("tools"));
            std::cout << nlohmann::json(tokens).dump() << '\n';
        }
        return 0;
    }
    const bool tensor = mode == "--tensor-core";
    require(tensor || mode == "--scalar", "Invalid comparison path");
    int cases;
    require(bool(std::cin >> cases) && cases > 0 && cases <= 256, "Invalid test count");
    Catalog primary(path);
    Model model(primary, true);
    auto table = Engrams::from_config(primary, cfg, 512);
    auto samples = prepare_layer_samples();
    {
        auto gpu = resident(model, table, 8, false, true, 0, false, tensor);
        require(bool(gpu->tensor_rows()) == tensor, "Unexpected prefill path");
        Scheduler scheduler(*gpu, 8, true);
        for (int index = 0; index < cases; ++index) {
            int prefix, length;
            require(bool(std::cin >> prefix >> length) && prefix > 0 && length >= prefix &&
                        length <= 2048, "Invalid sequence");
            std::vector<int> ids(length);
            for (auto &id : ids)
                require(bool(std::cin >> id) && id >= 0 && id < vocab, "Invalid input ID");
            auto job = std::make_shared<Job>();
            job->prompt.assign(ids.begin(), ids.begin() + prefix);
            job->count = length - prefix + 1;
            job->ignore_eos = true;
            job->sampling.temperature = 0;
            std::vector<float> logits;
            job->constrain = [&](std::vector<float> &row, int step) {
                require(std::all_of(row.begin(), row.end(), [](float v) { return std::isfinite(v); }),
                        "Non-finite scores");
                if (prefix + step == length)
                    logits = row;
                else {
                    std::fill(row.begin(), row.end(), -1.f);
                    row.at(ids.at(prefix + step)) = 1.f;
                }
            };
            require(scheduler.submit(job), "Layer test admission");
            int seen = 0;
            for (int id; (id = job->read()) != -1;)
                if (id >= 0) {
                    if (prefix + seen < length)
                        require(id == ids[prefix + seen], "Teacher history mismatch");
                    ++seen;
                }
            require(!job->failed && !job->cached && seen == job->count && logits.size() == vocab,
                    "Incomplete layer test");
            std::cout.write(reinterpret_cast<const char *>(samples), 40 * sizeof(LayerSample));
            std::cout.write(reinterpret_cast<const char *>(logits.data()), vocab * sizeof(float));
            require(bool(std::cout), "Layer comparison pipe failed");
        }
        scheduler.stop();
    }
    release_layer_samples();
} catch (...) {
    std::cerr << "Layer comparison failed\n";
    return 1;
}
#else
// Keep the serving kernels resident across independent histories. Read
// raw scores before replacing the row with the known next token. This
// test callback also disables drafting and the compact sampling path.
static void series(const toml::table &cfg) {
    Catalog primary(cfg["model"].value<std::string>().value());
    Model model(primary, true);
    auto table = Engrams::from_config(primary, cfg, 512);
    auto gpu = resident(model, table, 8, false, true, 1024, false, true);
    require(gpu->tensor_rows() > 0, "Tensor Core prefill unavailable");
    Scheduler scheduler(*gpu, 8, true);
    std::cout << "READY" << std::endl;
    int prefix, count;
    for (int index = 0; std::cin >> prefix; ++index) {
        require(bool(std::cin >> count) && prefix > 0 && prefix <= 2048 && count > 0 &&
                    count <= 256 && prefix + count <= 2048,
                "Invalid teacher window");
        auto job = std::make_shared<Job>();
        job->prompt.resize(prefix);
        std::vector<int> labels(count);
        for (auto *part : {&job->prompt, &labels})
            for (int &id : *part)
                require(bool(std::cin >> id) && id >= 0 && id < vocab, "Invalid teacher token");
        job->salt = std::to_string(index);
        job->count = count;
        job->ignore_eos = true;
        job->sampling.temperature = 0;
        require(!job->sampling.penalized(), "Unexpected teacher penalties");
        int rows = 0;
        job->constrain = [&](std::vector<float> &row, int step) {
            require(step == rows && row.size() == vocab, "Unexpected teacher position");
            std::cout.write(reinterpret_cast<const char *>(row.data()), vocab * sizeof(float));
            require(bool(std::cout), "Incomplete teacher output");
            std::fill(row.begin(), row.end(), -1.f);
            row.at(labels.at(step)) = 1.f;
            ++rows;
        };
        require(scheduler.submit(job), "Teacher submission failed");
        int seen = 0;
        for (int id; (id = job->read()) != -1;)
            if (id >= 0)
                require(id == labels.at(seen++), "Teacher history mismatch");
        require(!job->failed && !job->cached && rows == count && seen == count,
                "Incomplete teacher sequence");
        std::cout << std::flush;
    }
    require(std::cin.eof(), "Invalid teacher input");
    scheduler.stop();
}

int main(int argc, char **argv) try {
    if (argc == 3 && std::string(argv[2]) == "--series" && !isatty(STDOUT_FILENO)) {
        series(toml::parse_file(argv[1]));
        return 0;
    }
    bool tensor = argc == 3 && std::string(argv[2]) == "--tensor-core";
    require((argc == 2 || tensor) && !isatty(STDOUT_FILENO), "Use the paired numerical test driver");
    auto cfg = toml::parse_file(argv[1]);
    int prefix, count;
    require(bool(std::cin >> prefix >> count) && prefix > 0 && prefix <= limit && count > 0 &&
                count <= 512 && prefix + count <= limit,
            "Invalid fixture shape");
    std::vector<int> ids(prefix);
    Score score;
    score.expected.resize(count);
    for (auto *part : {&ids, &score.expected})
        for (int &id : *part)
            require(bool(std::cin >> id) && id >= 0 && id < vocab, "Invalid fixture ID");
    std::cin >> std::ws;
    require(std::cin.eof(), "Unexpected fixture suffix");
    Catalog primary(cfg["model"].value<std::string>().value());
    Model model(primary, false);
    auto table = Engrams::from_config(primary, cfg, 128);
    Sampling options;
    score.trace = [](const float *row) {
        std::cout.write(reinterpret_cast<const char *>(row), vocab * sizeof(float));
        require(bool(std::cout), "Trace write failed");
    };
    options.score = &score;
    options.tensor_core = tensor;
    generate(model, table, ids, count, options, false, [](int) {}, nullptr, true);
    require(score.observed == count, "Missing teacher rows");
} catch (...) {
    std::cerr << "Teacher forcing failed\n";
    return 1;
}
#endif
