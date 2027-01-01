#include "automatic.hpp"
#include "hub.hpp"
#include "chat.hpp"
#include "service.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <string_view>
#include <toml++/toml.hpp>

using namespace cordite;
#ifdef CORDITE_CUDA
// Before admitting clients, compare the two lookup paths in the same
// process. Use fixed input IDs, without invoking or changing the sampler.
static void verify_lookup(Resident &gpu, int slots) {
    require(gpu.hot.device && gpu.tensor_rows() >= 1024, "Device lookup check unavailable");
    constexpr int width = 1024, steps = 32;
    std::vector<int> ids(width + steps + 5);
    for (int i = 0; i < int(ids.size()); ++i)
        ids[i] = i % 47 == 7 ? eos : (i * 7919 + 123) % vocab;
    std::vector<Input> prompt(width);
    auto input = [&](int pos) -> Input {
        return {0, 0, pos, 0, ids.data(), int(ids.size()), {}, {}};
    };
    for (int i = 0; i < width; ++i)
        prompt[i] = input(i);
    std::vector<std::vector<float>> reference;
    for (bool device : {false, true}) {
        gpu.reset_lookup(device);
        size_t checked = 0;
        auto compare = [&](const float *logits, int n, bool record) {
            for (int j = 0; j < n; ++j, logits += vocab) {
                if (record)
                    reference.emplace_back(logits, logits + vocab);
                require(!std::memcmp(logits, reference.at(checked++).data(), vocab * sizeof(float)),
                        "GPU engram logit mismatch");
            }
        };
        std::vector<double> prefill, decode;
        for (int pass = 0; pass < 6; ++pass) {
            checked = 0;
            gpu.checkpoint(0, -1, false);
            auto start = Time::now();
            gpu.run(Pass::prefill, prompt);
            auto mid = Time::now();
            for (int i = 0; i < steps; ++i) {
                auto x = input(width + i);
                auto logits = gpu.run(Pass::decode, {&x, 1});
                if (!pass || pass == 5)
                    compare(logits, 1, !device && !pass);
            }
            auto end = Time::now();
            if (pass && pass < 5) {
                prefill.push_back(width / std::chrono::duration<double>(mid - start).count());
                decode.push_back(steps / std::chrono::duration<double>(end - mid).count());
            }
            if (pass && pass != 5)
                continue;
            std::array<Input, 5> verify;
            for (int i = 0; i < 5; ++i)
                verify[i] = input(width + steps + i);
            compare(gpu.run(Pass::verify, verify), 5, !device && !pass);
            std::vector<Input> lanes(slots);
            for (int i = 0; i < slots; ++i) {
                gpu.checkpoint(i, -1, false);
                lanes[i] = {i, i * 128, 0, 0, ids.data() + i, 1, {}, {}};
            }
            compare(gpu.run(Pass::decode, lanes), slots, !device && !pass);
        }
        auto median = [](auto &v) {
            std::sort(v.begin(), v.end());
            return (v[1] + v[2]) / 2;
        };
        gpu.maintain_hot(false);
        require(gpu.hot.hits && gpu.hot.uploads, "Missing engram hits or fills");
        std::cerr << "Engram check lookup=" << (device ? "device" : "auto")
                  << " vectors=" << checked << " prefill_tps=" << median(prefill)
                  << " teacher_decode_tps=" << median(decode) << " hits=" << gpu.hot.hits
                  << " fills=" << gpu.hot.uploads << "\n";
    }
    gpu.tier(true);
    require(!gpu.hot.mib && !gpu.hot.device, "GPU rows overlap long KV");
    gpu.reset_lookup(true);
}
#endif
template <class T> static T number(const std::string &text) {
    T value{};
    auto end = text.data() + text.size();
    auto [after, error] = std::from_chars(text.data(), end, value);
    require(error == std::errc{} && after == end && std::isfinite(value), "Invalid numeric option");
    return value;
}
int main(int argc, char **argv) try {
    std::string snapshot;
    char serve_command[] = "serve", model_option[] = "--model";
    char *automatic_args[] = {argv[0], serve_command, model_option, nullptr, nullptr, nullptr, nullptr};
    bool from_hub = argc >= 3 && std::string_view(argv[1]) == "serve" && std::string_view(argv[2]) == "--hf";
    if (argc == 1 || from_hub) {
        bool plan = from_hub && argc == 4 && std::string_view(argv[3]) == "--plan";
        bool override_vocab = from_hub && argc == 5 && std::string_view(argv[3]) == "--draft-vocab";
        require(argc == 1 || argc == 3 || plan || override_vocab,
                "Use serve --hf [--plan | --draft-vocab MODE] or serve --model DIR");
        if (override_vocab) {
            parse_draft_vocab(argv[4]); // Reject invalid options before resolving weights.
            automatic_args[4] = argv[3];
            automatic_args[5] = argv[4];
        }
#ifndef CORDITE_CUDA
        require(plan, "Automatic serving requires CUDA. See cordite --help");
#endif
        auto setting = std::getenv("HF_HUB_OFFLINE");
        std::string offline = setting ? setting : "";
        for (auto &ch : offline)
            ch = char(std::tolower(static_cast<unsigned char>(ch)));
        snapshot = hub::resolve(hub::cache_dir(), plan, offline == "1" || offline == "true" ||
                                                        offline == "yes" || offline == "on").string();
        if (plan)
            return 0;
        automatic_args[3] = snapshot.data();
        argc = override_vocab ? 6 : 4;
        argv = automatic_args;
    }
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        std::cout << R"(Cordite | Qwen4-35B-A3B on two RTX 3090s

Usage: cordite
       cordite serve --hf [--plan | --draft-vocab MODE]
       Download missing weights into the Hugging Face cache and serve on loopback.
       With --hf, --plan checks download space only.
       cordite COMMAND [--config local.toml] [OPTIONS]
       cordite serve --model CHECKPOINT [--engrams BF16_DIR] [--plan]
       Choose a warm cache, GPU transport and slot count automatically.
       --plan prints the configuration without starting a server.
  hardware    Report device and memory capabilities
  inspect     Check model and engram files
  encode      Tokenize stdin
  decode      Decode token IDs
  rows        Inspect engram row addresses
  probe       Emit a binary GPU diagnostic trace
  score       Score a token sequence
  generate    Complete stdin with --count N, optionally --chat
  serve       Start the HTTP API with optional --vision --long-kv --warm
  generate and serve accept --draft-vocab adaptive|prompt|70k|103k|full (default adaptive)

See docs/CLI.md for options and docs/SERVING.md for API examples.
)";
#ifndef CORDITE_CUDA
        std::cout << "CPU-only build. Use the sm86 preset for inference.\n";
#endif
        return 0;
    }
    require(argc >= 2,
            "Expected hardware, inspect, encode, decode, rows, probe, score, generate or serve");
    std::string cmd = argv[1];
    if (cmd == "hardware") {
#ifdef _WIN32
        auto mem = automatic::memory();
        std::cout << "Available RAM (MiB) " << mem.available << "\n";
#else
        std::ifstream status("/proc/self/status");
        for (std::string s; std::getline(status, s);)
            if (s.starts_with("Cpus_allowed_list") || s.starts_with("Mems_allowed_list"))
                std::cout << s << "\n";
        std::string line;
        std::getline(std::ifstream("/proc/self/cgroup"), line);
        auto path = "/sys/fs/cgroup" + line.substr(line.rfind(':') + 1);
        for (auto key : {"memory.max", "memory.high", "memory.swap.max"}) {
            std::string value;
            std::ifstream(path + "/" + key) >> value;
            std::cout << key << " " << value << "\n";
        }
#endif
#ifdef CORDITE_CUDA
        hardware();
#else
        std::cout << "CPU-only build\n";
#endif
        return 0;
    }
    std::map<std::string, std::string> args;
    std::set<std::string> flags;
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--plan" || k == "--verify-hot" || k == "--tensor-core" || k == "--scalar-prefill" || k == "--shard-hot" || k == "--vision" ||
            k == "--long-kv" || k == "--messages" || k == "--json" || k == "--batch" ||
            k == "--lookup" || k == "--staged" || k == "--chat" || k == "--benchmark" ||
            k == "--adaptive" || k == "--eager" || k == "--rejection" || k == "--mtp" ||
            k == "--special" || k == "--graphs" || k == "--host" || k == "--warm" || k == "--ids")
            flags.insert(k);
        else {
            static const std::set<std::string> allowed{
                "--model", "--engrams", "--draft-vocab",
                "--hot-mib", "--port",      "--bind",   "--slots",       "--effort",
                "--config",  "--cache-mib", "--count",  "--temperature", "--top-k",
                "--top-p",   "--seed",      "--repeat", "--depth", "--min-p",
                "--presence-penalty", "--frequency-penalty", "--repetition-penalty"};
            require(allowed.contains(k) && i + 1 < argc, "Invalid option");
            args[k] = argv[++i];
        }
    }
    require(cmd == "serve" || (!flags.contains("--verify-hot") && !args.contains("--hot-mib") && !args.contains("--port") &&
                               !args.contains("--bind") && !args.contains("--slots") &&
                               !flags.contains("--vision") && !flags.contains("--shard-hot")),
            "Server options require serve");
    require(!flags.contains("--scalar-prefill") || !flags.contains("--tensor-core"),
            "Choose one prefill mode");
    require(cmd == "serve" || cmd == "generate" ||
                (!flags.contains("--tensor-core") && !flags.contains("--scalar-prefill")),
            "Prefill options require serve or generate");
    require(!flags.contains("--tensor-core") || !flags.contains("--eager"),
            "Tensor Core prefill requires graph execution");
    const bool allow_long = flags.contains("--long-kv");
    require(!allow_long || cmd == "serve" || cmd == "generate", "--long-kv requires generate");
    const int capacity = allow_long ? long_limit : limit;
    const bool batch = flags.contains("--batch");
    if (batch)
        require(cmd == "generate" && !flags.contains("--benchmark") && !flags.contains("--eager") &&
                    !args.contains("--repeat"),
                "Batch mode requires ordinary graph generation");
    require(!args.contains("--draft-vocab") || cmd == "serve" || cmd == "generate",
            "--draft-vocab requires serve or generate");
    const bool autostart = args.contains("--model");
    require(autostart || (!args.contains("--engrams") && !flags.contains("--plan")),
            "--plan and --engrams require serve --model");
    if (autostart) {
        require(cmd == "serve" && !args.contains("--config") && !args.at("--model").empty(),
                "Use serve --model DIR or serve --config FILE");
        require(!args.contains("--engrams") || !args.at("--engrams").empty(), "Missing BF16 directory");
        require(!args.contains("--bind") || args.at("--bind") == "127.0.0.1",
                "Use a server configuration for a non-loopback bind");
        auto validate = [&](const char *key, int maximum) {
            if (args.contains(key)) {
                int n = number<int>(args.at(key));
                require(n > 0 && n <= maximum, std::string("Invalid ") + key);
            }
        };
        validate("--slots", 8);
        validate("--cache-mib", Cache::max_mib);
        validate("--port", 65535);
        flags.insert("--warm");
#ifdef CORDITE_CUDA
        if (!flags.contains("--plan"))
            automatic::ensure_scope(argc, argv);
#else
        throw std::runtime_error("Automatic serving requires CUDA");
#endif
    }
    auto cfg = autostart ? toml::table{{"model", args.at("--model")}}
                         : toml::parse_file(args.contains("--config") ? args.at("--config") : "local.toml");
    DraftVocab draft_vocab = DraftVocab::adaptive;
    if (args.contains("--draft-vocab"))
        draft_vocab = parse_draft_vocab(args.at("--draft-vocab"));
    else if ((cmd == "serve" || cmd == "generate") && cfg["server"]["draft_vocab"]) {
        auto mode = cfg["server"]["draft_vocab"].value<std::string>();
        require(mode.has_value(), "Expected a string for draft_vocab");
        draft_vocab = parse_draft_vocab(*mode);
    }
    const bool tensor_prefill = flags.contains("--tensor-core") ||
                                (!flags.contains("--scalar-prefill") &&
                                 (cmd != "serve" || cfg["server"]["tensor_core"].value_or(true)));
    auto dir = cfg["model"].value<std::string>().value();
    auto input = [] {
        std::string text;
        char chunk[8192];
        while (std::cin.read(chunk, sizeof(chunk)) || std::cin.gcount()) {
            text.append(chunk, std::cin.gcount());
            require(text.size() <= 16 * 1024 * 1024, "Input too large");
        }
        require(!text.empty(), "Empty prompt");
        return text;
    };
    bool messages = flags.contains("--messages");
    bool chat = messages || flags.contains("--chat");
    bool json = flags.contains("--json");
    std::string effort = args.contains("--effort") ? args.at("--effort") : "off";
    require(!chat || (!flags.contains("--special") && !(messages && flags.contains("--chat")) &&
                      (cmd == "generate" || cmd == "encode" || cmd == "rows" ||
                       (cmd == "decode" && !messages))),
            "Choose either --messages or --chat without --special");
    require(chat || cmd == "serve" || !args.contains("--effort"), "Reasoning effort requires chat");
    require(!json || (chat && !flags.contains("--ids") && !flags.contains("--benchmark") &&
                      (cmd == "generate" || cmd == "decode")),
            "JSON requires chat generation or chat decoding");
    auto print_json = [](const nlohmann::json &value) {
        std::cout << value.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
    };
    auto encode = [&](const Tokenizer &tok, const std::string &text) {
        if (!chat)
            return tok.encode(text, flags.contains("--special"));
        Chat renderer(tok, effort);
        if (messages)
            return renderer.render(nlohmann::json::parse(text, nullptr, false));
        return renderer.render(nlohmann::json::array({{{"role", "user"}, {"content", text}}}));
    };
    if (cmd == "decode") {
        Tokenizer tok(dir);
        if (chat)
            Chat(tok, effort);
        std::istringstream stream(input());
        std::string text;
        ChatOutput output(effort != "off");
        size_t size = 0;
        for (std::string field; stream >> field;) {
            int id = number<int>(field);
            require(id >= 0 && id < vocab && ++size <= long_limit, "Invalid token sequence");
            if (chat)
                output.collect(tok, id);
            else
                text += tok.decode(id);
        }
        require(size, "Expected token IDs");
        if (json)
            print_json(output.result());
        else
            std::cout << (chat ? output.content : text);
        return 0;
    }
    if (cmd == "encode") {
        Tokenizer tok(dir);
        auto ids = encode(tok, input());
        for (auto id : ids)
            std::cout << id << " ";
        std::cout << "\n";
        return 0;
    }
    if (cmd == "score") {
        require(args.contains("--count"), "Specify the number of suffix tokens with --count");
        for (const auto &[key, value] : args)
            require(key == "--count" || key == "--config" || key == "--cache-mib",
                    "Scoring uses the unfiltered distribution");
        for (const auto &flag : flags)
            require(flag == "--special" || flag == "--host", "Invalid scoring flag");
    }
    require(cmd == "serve" || cmd == "score" || cmd == "inspect" || cmd == "generate" ||
                cmd == "probe" || cmd == "rows",
            "Unknown command");
    require(cmd == "generate" || !flags.contains("--graphs"), "Graph mode requires generate");
    Catalog primary(dir);
    if (flags.contains("--staged"))
        flags.insert("--adaptive");
    bool mtp = flags.contains("--lookup") || flags.contains("--mtp") || flags.contains("--rejection") ||
               args.contains("--depth") || flags.contains("--adaptive");
    require(!flags.contains("--adaptive") || !args.contains("--depth"),
            "Choose fixed depth or adaptive");
    require(!flags.contains("--eager") || (!mtp && !flags.contains("--graphs")),
            "Eager mode cannot use graphs or MTP");
    // With no execution flags, use seeded target verification when enough output tokens remain.
    // An explicit --graphs keeps target-only replay available for comparison.
    bool auto_mtp =
        cmd == "generate" && !flags.contains("--eager") && !flags.contains("--graphs") && !mtp;
    if (auto_mtp)
        flags.insert("--graphs");
    if (mtp)
        flags.insert("--graphs");
    require(!mtp || cmd == "generate" || cmd == "inspect", "MTP only supports generate or inspect");
    int count = args.contains("--count") ? number<int>(args.at("--count")) : 1;
    std::vector<int> ids;
    std::unique_ptr<Tokenizer> tok;
    std::vector<BatchItem> requests;
    if (cmd == "score" || cmd == "rows" || cmd == "generate") {
        tok = std::make_unique<Tokenizer>(dir);
        if (batch) {
            require(count > 0 && count <= capacity, "Invalid generation count");
            std::istringstream stream(input());
            for (std::string line; std::getline(stream, line);) {
                auto item = nlohmann::json::parse(line, nullptr, false);
                auto key = messages ? "messages" : "prompt";
                require(item.is_object() && item.contains(key) &&
                            (messages ? item[key].is_array() : item[key].is_string()) &&
                            (!item.contains("cache_salt") || item["cache_salt"].is_string()),
                        "Expected one request object per line");
                require(item.size() == 1 + size_t(item.contains("cache_salt")),
                        "Unsupported batch field");
                require(requests.size() < 64, "At most 64 sequential prompts");
                auto &request = requests.emplace_back();
                request.prompt = messages ? Chat(*tok, effort).render(item[key])
                                          : encode(*tok, item[key].get_ref<const std::string &>());
                request.salt = item.value("cache_salt", std::string{});
                require(!request.prompt.empty() && request.prompt.size() + count <= capacity,
                        "Invalid batch request length");
            }
            require(!requests.empty(), "Empty batch");
            ids = requests.front().prompt;
        } else
            ids = encode(*tok, input());
    }
    if (cmd == "probe") {
        constexpr std::array fixture{760, 2614, 315, 9822};
        require(count > 0 && count <= int(fixture.size()), "Probe length must be 1 to 4");
        for (int i = 0; i < count; ++i)
            ids.push_back(fixture[i]);
    }
    if (cmd == "score")
        require(count > 0 && size_t(count) < ids.size() && ids.size() <= limit,
                "Scoring requires a nonempty prefix and suffix within the context limit");
    int depth = args.contains("--depth") ? number<int>(args.at("--depth")) : 3;
    require(depth >= 1 && depth <= 4, "Depth must be 1 through 4");
    if (flags.contains("--adaptive"))
        depth = 0;
    if (cmd == "generate") {
        int width = depth ? depth + 1 : 5;
        mtp = (mtp || auto_mtp) && count > width;
    }
    Model model(primary, mtp || cmd == "serve");
    int cache_mib = cmd == "inspect"               ? 1
                    : args.contains("--cache-mib") ? number<int>(args.at("--cache-mib"))
                    : autostart                    ? 0
                                                   : cfg["cache_mib"].value<int>().value();
    bool warm = flags.contains("--warm") && (cmd == "serve" || cmd == "rows" || cmd == "generate");
    int hot = 0;
    if (cmd == "serve") {
        auto option = cfg["server"]["hot_mib"];
        auto mode = args.contains("--hot-mib") ? args.at("--hot-mib") : option.value_or(std::string{});
        hot = mode == "auto"             ? auto_hot
              : mode == "device"         ? device_hot
              : args.contains("--hot-mib") ? number<int>(args.at("--hot-mib"))
              : option                     ? option.value<int>().value_or(-1)
                                           : 0;
        require(mode == "auto" || mode == "device" || (hot >= 0 && hot <= hot_limit_mib),
                "Invalid hot cache size");
    }
#ifdef CORDITE_CUDA
    if (autostart) {
        auto gpu = placement(tensor_prefill && !flags.contains("--host"));
        if (flags.contains("--host"))
            gpu.peer = gpu.nvlink = false;
        auto source = args.contains("--engrams") ? args.at("--engrams") : "";
        bool packed = primary.tensors.contains("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale");
        auto format = packed && source.empty() ? EngramFormat::fp8 : EngramFormat::bf16;
        if (format == EngramFormat::fp8 && gpu.nvlink && !args.contains("--hot-mib"))
            hot = device_hot;
        auto mem = automatic::memory();
        std::cerr << "Available RAM MiB=" << mem.available << " free VRAM MiB=" << gpu.free_mib[0]
                  << "," << gpu.free_mib[1] << " display or unknown=" << gpu.display[0] << "," << gpu.display[1] << "\n";
        auto layout = automatic::layout(gpu, args.contains("--slots") ? number<int>(args.at("--slots")) : 0);
        cache_mib = automatic::cache_budget(mem, format, !hot, cache_mib);
        cfg = automatic::profile(dir, source, format, gpu, tensor_prefill, layout, cache_mib, hot);
        cfg["server"].as_table()->insert_or_assign("draft_vocab", draft_vocab_name(draft_vocab));
        if (flags.contains("--shard-hot"))
            cfg["server"].as_table()->insert_or_assign("shard_hot", true);
        if (args.contains("--effort"))
            cfg["server"].as_table()->insert_or_assign("effort", effort);
        if (args.contains("--port"))
            cfg["server"].as_table()->insert_or_assign("port", number<int>(args.at("--port")));
        std::cerr << "Warm " << cfg["engram_format"].value<std::string>().value() << " cache MiB=" << cache_mib
                  << " compression=" << Engrams::use_compression(cfg, cache_mib, true, hot)
                  << " slots=" << layout.slots << " vision_device=" << layout.vision_device << "\n";
        if (flags.contains("--plan")) {
            std::cout << cfg << "\n";
            return 0;
        }
    }
#endif
    auto table = Engrams::from_config(primary, cfg, cache_mib, warm, hot);
    if (cmd == "serve") {
#ifdef CORDITE_CUDA
        Settings s;
        s.fp8_engrams = table.cache.fp8();
        s.host_rows = table.cache.capacity();
        auto settings = cfg["server"];
        s.port =
            args.contains("--port") ? number<int>(args.at("--port")) : settings["port"].value_or(5000);
        s.slots =
            args.contains("--slots") ? number<int>(args.at("--slots")) : settings["slots"].value_or(8);
        s.host = args.contains("--bind") ? args.at("--bind") : settings["bind"].value_or("127.0.0.1");
        s.model = settings["name"].value_or("qwen4-35b-a3b");
        s.effort = args.contains("--effort") ? effort : settings["effort"].value_or("off");
        s.extended = allow_long || settings["long_kv"].value_or(false);
        s.vision = flags.contains("--vision") || settings["vision"].value_or(false);
        int vision_device = settings["vision_device"].value_or(0);
        require(vision_device == 0 || vision_device == 1, "Invalid vision device");
        s.accept_any_model_name = settings["accept_any_model_name"].value_or(s.accept_any_model_name);
        s.prefix_cache = settings["prefix_cache"].value_or(false);
        s.search = settings["search"].value_or(false);
        s.remote_images = settings["remote_images"].value_or(false);
        auto list = [&](auto key, auto &out) {
            if (auto arr = settings[key].as_array())
                for (auto &v : *arr)
                    out.push_back(v.template value<std::string>().value());
        };
        list("aliases", s.aliases);
        list("image_hosts", s.image_hosts);
        if (auto key = std::getenv("CORDITE_API_KEY"))
            s.secret = key;
        require(!settings["require_key"].value_or(false) || !s.secret.empty(), "Missing CORDITE_API_KEY");
        require(s.port > 0 && s.port <= 65535 && s.slots > 0 && s.slots <= 8,
                "Invalid server settings");
        Tokenizer tokenizer(dir);
        Chat(tokenizer, s.effort);
        if (warm)
            table.warm();
        s.compressed_bytes = table.compressed_bytes();
        bool shard = flags.contains("--shard-hot") || settings["shard_hot"].value_or(false);
        std::cerr << "Loading GPU weights and graphs, slots=" << s.slots << " vision=" << s.vision
                  << " context=" << (s.extended ? long_limit : limit) << "\n";
        ExecutionOptions options{settings["group_verify"].value_or(false),
                                 settings["shard_draft"].value_or(false),
                                 settings["prepare_prefill"].value_or(false),
                                 settings["direct_top"].value_or(false),
                                 settings["pool_only"].value_or(false)};
        options.stripe_mix = settings["stripe_mix"].value_or(false);
        options.scan_index = settings["scan_index"].value_or(false);
        options.batch_select = settings["batch_select"].value_or(false);
        options.presence_top = settings["presence_top"].value_or(true);
        options.group_decode = settings["group_decode"].value_or(true);
        options.batch_pair = settings["batch_pair"].value_or(false);
        s.draft_vocab = draft_vocab;
        options.vision_on_second = s.vision && vision_device == 1;
        options.reduced_draft = s.draft_vocab != DraftVocab::full;
        auto backend = resident(model, table, s.slots, flags.contains("--host"), s.extended, hot, shard,
                                tensor_prefill, options);
        auto vision = s.vision ? make_vision(primary, vision_device) : nullptr;
        if (hot == device_hot && !backend->hot.device)
            std::cerr << "GPU lookup unavailable, using automatic cache policy\n";
        if (flags.contains("--verify-hot"))
            verify_lookup(*backend, s.slots);
        Scheduler scheduler(*backend, s.slots, s.extended, &table.cache);
        return serve(s, tokenizer, scheduler, vision.get());
#else
        throw std::runtime_error("Serving requires CUDA");
#endif
    }
    if (cmd == "inspect") {
        std::map<std::pair<int, int>, int> formats;
        for (auto f : model.formats)
            formats[{f.bits, f.group}]++;
        for (auto [f, n] : formats)
            std::cout << "INT" << f.first << " group=" << f.second << " layers=" << n << "\n";
        std::cout << "rank_weight_bytes=" << model.rank_bytes
                  << (table.cache.fp8() ? " FP8_rows=" : " BF16_rows=") << Cache::domain << "\n";
        return 0;
    }

    if (cmd == "rows") {
        if (flags.contains("--warm"))
            table.warm();
        int prev = eos, older = eos;
        Embedding data;
        for (int id : ids) {
            table.fetch(id, prev, older, data);
            for (auto r : table.hash(id, prev, older))
                std::cout << r << " ";
            std::cout << "\n";
            older = prev;
            prev = id;
        }
    } else {
#ifdef CORDITE_CUDA
        if (cmd == "score") {
            Score score;
            score.expected.assign(ids.end() - count, ids.end());
            ids.resize(ids.size() - count);
            Sampling sampling;
            sampling.score = &score;
            generate(
                model, table, ids, count, sampling, flags.contains("--host"), [](int) {}, nullptr,
                true);
            require(score.observed == count, "Incomplete score");
            std::cout.precision(10);
            std::cout << "tokens=" << score.observed << " top1_correct=" << score.correct
                      << " mean_nll=" << score.nll / score.observed << "\n";
            return 0;
        }
        if (cmd == "probe") {
            Probe probe;
            generate(model, table, ids, 1, {}, flags.contains("--host"), [](int) {}, &probe);
            std::cout.write(reinterpret_cast<const char *>(probe.rms.data()), sizeof(probe.rms));
            std::cout.write(reinterpret_cast<const char *>(probe.routes.data()), sizeof(probe.routes));
            std::cout.write(reinterpret_cast<const char *>(probe.logits.data()), vocab * sizeof(float));
            return 0;
        }
        auto s = Sampling::qwen(!chat || effort != "off");
        s.draft_vocab = draft_vocab;
        s.long_kv = allow_long;
        s.tensor_core = tensor_prefill;
        if (args.contains("--temperature"))
            s.temperature = number<float>(args.at("--temperature"));
        if (args.contains("--top-k"))
            s.top_k = number<int>(args.at("--top-k"));
        if (args.contains("--top-p"))
            s.top_p = number<float>(args.at("--top-p"));
        if (args.contains("--min-p"))
            s.min_p = number<float>(args.at("--min-p"));
        if (args.contains("--presence-penalty"))
            s.presence = number<float>(args.at("--presence-penalty"));
        if (args.contains("--frequency-penalty"))
            s.frequency = number<float>(args.at("--frequency-penalty"));
        if (args.contains("--repetition-penalty"))
            s.repetition = number<float>(args.at("--repetition-penalty"));
        if (args.contains("--seed"))
            s.seed = number<uint64_t>(args.at("--seed"));
        s.rejection = flags.contains("--rejection");
        require(!s.rejection || (s.temperature > 0 && s.top_k <= 32),
                "Rejection sampling needs temperature > 0 and top-k <= 32");
        if (batch)
            s.batch = &requests;
        s.depth = depth;
        s.lookup = flags.contains("--lookup");
        s.staged = flags.contains("--staged");
        s.benchmark = flags.contains("--benchmark");
        require(!s.benchmark || (flags.contains("--graphs") && count > 128),
                "Benchmark requires graphs and over 128 output tokens");
        require(count > 0 && count <= capacity && ids.size() + count <= capacity,
                "Request exceeds context cap (262144 by default, 1048576 with --long-kv)");
        require(s.temperature >= 0 && s.top_p > 0 && s.top_p <= 1 && s.top_k >= 1 && s.top_k <= vocab &&
                    s.min_p >= 0 && s.min_p <= 1 && std::abs(s.presence) <= 2 &&
                    std::abs(s.frequency) <= 2 && s.repetition > 0 && s.repetition <= 100,
                "Invalid sampling parameters");
        if (flags.contains("--warm"))
            table.warm();
        int repeat = args.contains("--repeat") ? number<int>(args.at("--repeat")) : 1;
        require(repeat >= 1 && repeat <= 100 && (repeat == 1 || flags.contains("--graphs")),
                "Repeat requires graphs and a count from 1 to 100");
        ChatOutput parsed(effort != "off");
        generate(
            model, table, ids, count, s, flags.contains("--host"),
            [&](int id) {
                if (s.benchmark)
                    return;
                if (json) {
                    parsed.collect(*tok, id);
                    return;
                }
                if (flags.contains("--ids"))
                    std::cout << id << " ";
                else if (!chat || parsed.push(id) == ChatOutput::Channel::answer)
                    std::cout << tok->decode(id);
                std::cout.flush();
            },
            nullptr, flags.contains("--graphs"), repeat);
        if (batch) {
            for (const auto &item : requests) {
                nlohmann::json result;
                if (json || (chat && !flags.contains("--ids"))) {
                    ChatOutput reply(effort != "off");
                    for (int id : item.output)
                        reply.collect(*tok, id);
                    result = reply.result();
                } else
                    result["output_ids"] = item.output;
                result["prompt_tokens"] = item.prompt.size();
                result["cached_tokens"] = item.cached;
                result["completion_tokens"] = item.output.size();
                print_json(result);
            }
        } else if (json)
            print_json(parsed.result());
        else
            std::cout << "\n";
#else
        throw std::runtime_error("CUDA build required");
#endif
    }
    std::cerr << "engram_hits=" << table.cache.hits << " misses=" << table.cache.misses << "\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "Cordite error: " << e.what() << "\n";
    return 1;
}
