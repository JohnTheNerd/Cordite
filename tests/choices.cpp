// Test-only ranking.
#include "scheduler.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <toml++/toml.hpp>
#include <unistd.h>
using namespace cordite;

int main(int argc, char **argv) try {
    bool full = argc == 3 && std::string(argv[2]) == "--suite-logits";
    require(!full || !isatty(STDOUT_FILENO), "Expected a binary output stream");
    bool suite = full || (argc == 3 && std::string(argv[2]) == "--suite");
    bool tensor = suite || (argc == 3 && std::string(argv[2]) == "--hard-tensor");
    bool hard = tensor || (argc == 3 && std::string(argv[2]) == "--hard");
    require(argc == 2 || hard, "Expected configuration");
    auto cfg = toml::parse_file(argv[1]);
    Catalog primary(cfg["model"].value<std::string>().value());
    Model m(primary, true);
    auto table = Engrams::from_config(primary, cfg, 512);
    auto gpu = resident(m, table, 8, false, true, 1024, false, tensor);
    if (tensor)
        require(gpu->tensor_rows() > 0, "Missing Tensor Core prefill");
    Scheduler server(*gpu, 8, true);
    std::vector<int> choices(hard ? 10 : 4);
    for (auto &id : choices)
        require(bool(std::cin >> id) && id >= 0 && id < vocab, "Invalid choice");
    int count = hard ? 300 : 100;
    if (suite)
        require(bool(std::cin >> count) && count > 0 && count <= 12032, "Invalid suite size");
    for (int row = 0; row < count; ++row) {
        int length;
        require(bool(std::cin >> length) && length > 0 && length <= (hard ? 2048 : 512),
                "Invalid question");
        auto job = std::make_shared<Job>();
        job->prompt.resize(length);
        for (int &id : job->prompt)
            require(bool(std::cin >> id) && id >= 0 && id < vocab, "Invalid token");
        job->salt = std::to_string(row);
        job->count = 1;
        job->sampling.temperature = 0;
        job->ignore_eos = true;
        int winner = -1;
        std::vector<float> result;
        job->constrain = [&](std::vector<float> &scores, int) {
            for (int id : choices)
                require(std::isfinite(scores.at(id)), "Invalid answer score");
            if (full)
                result = scores;
            else if (hard)
                for (int id : choices)
                    result.push_back(scores[id]);
            winner = *std::max_element(choices.begin(), choices.end(),
                                       [&](int a, int b) { return scores[a] < scores[b]; });
        };
        require(server.submit(job), "Submission failed");
        auto read = [&] {
            int id;
            do {
                id = job->read();
            } while (id == -2);
            return id;
        };
        int token = read();
        require(token >= 0 && read() == -1 && !job->failed && !job->cached && winner >= 0,
                "Incomplete answer");
        if (full) {
            require(result.size() == vocab && token == std::max_element(result.begin(), result.end()) -
                                                           result.begin(), "Unexpected greedy result");
            require(bool(std::cout.write(reinterpret_cast<const char *>(result.data()),
                                         vocab * sizeof(float))), "Incomplete logits");
            continue;
        }
        if (hard) {
            require(result.size() == choices.size(), "Missing scores");
            for (float value : result)
                std::cout << std::setprecision(9) << value << ' ';
            if (suite)
                std::cout << token;
            std::cout << std::endl;
            continue;
        }
        std::cout << token << " " << winner << "\n";
    }
} catch (...) {
    std::cerr << "Choice scoring failed\n";
    return 1;
}
