// Offline synthetic API checks. No credentials, external servers or hardware changes.
#include "service.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <toml++/toml.hpp>
using namespace cordite;
namespace {
struct Backend : Resident {
    std::vector<int> reply, prompt;
    std::vector<int> alternatives;
    std::vector<std::pair<int, float>> fixed_logits;
    int start = -1;
    std::vector<float> scores = std::vector<float>(vocab * 8);
    void tier(bool) override {}
    void checkpoint(int, int, bool save) override {
        if (!save)
            start = -1;
    }
    void stash(int, int) override {}
    const float *run(Pass pass, std::span<const Input> rows, int) override {
        if (pass == Pass::prefill)
            return nullptr;
        if (start < 0) {
            start = rows[0].pos;
            prompt.assign(rows[0].ids, rows[0].ids + start + 1);
        }
        for (size_t i = 0; i < rows.size(); i++) {
            int at = rows[i].pos - start + int(pass == Pass::draft);
            auto row = scores.data() + i * vocab;
            std::fill_n(row, vocab, -100.f);
            if (!fixed_logits.empty()) {
                for (auto [id, value] : fixed_logits)
                    row[id] = value;
                continue;
            }
            for (size_t k = 0; k < alternatives.size(); ++k)
                row[alternatives[k]] = -10.f - float(k) * 5;
            row[at < int(reply.size()) ? reply.at(at) : im_end] = 100;
        }
        return scores.data();
    }
};
struct Stream : Sink {
    std::vector<Json> events;
    int done = 0;
    bool disconnected() override { return false; }
    void begin() override {
        events.clear();
        done = 0;
    }
    void send(const std::string &name, const std::string &d) override {
        require(!done, "Event sent after stream terminator");
        if (d == "[DONE]") {
            ++done;
            return;
        }
        events.push_back(Json::parse(d));
        require(name.empty() || events.back().at("type") == name, "Event name and type disagree");
    }
};
} // namespace
// Check every reachable branch for a small schema, including choices
// sharing token prefixes. Use real checkpoint tokens for all comparisons.
static void check_tool_syntax(const Tokenizer &tok) {
    const std::vector<std::string> names{"lookup", "lookup_url", "look_up"};
    const std::vector<std::string> fields{"url", "urls", "__labels__", "count", "é"};
    Json tools = Json::array();
    for (auto &name : names) {
        Json schema = {{"type", "object"}, {"required", {"url", "__labels__"}}};
        for (auto &key : fields)
            schema["properties"][key] = {{"type", "string"}};
        tools.push_back({{"type", "function"}, {"function", {{"name", name}, {"parameters", schema}}}});
    }
    Job job;
    const std::set<std::string> guided(names.begin(), names.end());
    constrain_tools(job, tok, tools, guided, true);
    std::vector<int> allowed;
    auto step = [&](int token) {
        require(allowed.empty() || std::find(allowed.begin(), allowed.end(), token) != allowed.end(),
                "Valid tool token excluded");
        allowed = job.tool_step(token);
    };
    auto free_text = [&](const std::string &text) {
        for (int token : tok.encode(text)) {
            require(allowed.empty(), "Unrelated text was restricted");
            step(token);
        }
    };
    // An example tool call in reasoning cannot enable the mask.
    step(call_start);
    free_text("arbitrary example");
    step(call_end);
    step(think_close);
    free_text("prose <tool_call> with ordinary text, including __labels__");
    auto choose = [&](const std::vector<std::string> &options, int chosen) {
        std::vector<std::vector<int>> paths;
        for (auto &s : options)
            paths.push_back(tok.encode(s));
        auto target = paths.at(chosen);
        for (size_t i = 0; i < target.size(); ++i) {
            std::set<int> expected;
            for (auto &path : paths)
                expected.insert(path.at(i));
            if (options[chosen].starts_with("<parameter=") && i + 1 == target.size() &&
                target[i] == tok.encode("\n").at(0))
                expected.insert(tok.encode("\n\n").at(0));
            require(allowed == std::vector<int>(expected.begin(), expected.end()),
                    "Unexpected token allowed in a tool tag");
            step(target[i]);
            std::erase_if(paths, [&](const auto &path) { return path[i] != target[i]; });
        }
    };
    // Every permutation of all subsets containing both required fields.
    int completed = 0;
    for (int mask = 0; mask < 32; ++mask) {
        if ((mask & 5) != 5)
            continue;
        std::vector<int> order;
        for (int i = 0; i < 5; ++i)
            if (mask & (1 << i))
                order.push_back(i);
        do {
            step(call_start);
            std::vector<std::string> functions;
            for (auto &s : names)
                functions.push_back("\n<function=" + s + ">\n");
            choose(functions, completed % names.size());
            int seen = 0;
            auto field = [&](int which) {
                std::vector<std::string> options;
                int chosen = -1;
                for (int k = 0; k < 5; ++k)
                    if (!(seen & (1 << k))) {
                        if (which == k)
                            chosen = options.size();
                        options.push_back("<parameter=" + fields[k] + ">\n");
                    }
                if ((seen & 5) == 5) {
                    if (which < 0)
                        chosen = options.size();
                    options.push_back("</function>\n");
                }
                choose(options, chosen);
            };
            for (int i : order) {
                field(i);
                seen |= 1 << i;
                free_text("literal <> à, 123.45\nnext line 🐈");
                auto close = std::string("\n</parameter>\n");
                if (completed % 2) {
                    for (char c : close)
                        for (int id : tok.encode(std::string(1, c)))
                            step(id);
                } else
                    for (int id : tok.encode(close))
                        step(id);
            }
            field(-1);
            require(allowed == std::vector<int>{call_end}, "Missing tool terminator");
            step(call_end);
            require(allowed.empty(), "Mask leaked across calls");
            ++completed;
        } while (std::next_permutation(order.begin(), order.end()));
    }
    require(completed == 212, "Missing field permutations");
    // Check every vocabulary piece, including whitespace and opening
    // punctuation merged with a quote. Nullable unions remain free.
    for (auto type : {"object", "array", "string", "nullable"}) {
        auto &prop = tools[0]["function"]["parameters"]["properties"]["url"];
        prop["type"] = std::string(type) == "nullable" ? Json::array({"object", "null"}) : Json(type);
        constrain_tools(job, tok, tools, guided, false);
        for (int token : tok.encode("<tool_call>\n<function=lookup>\n<parameter=url>\n", true))
            step(token);
        if (std::string(type) == "nullable" || std::string(type) == "string") {
            require(allowed.empty(), "Ambiguous or textual value restricted");
            continue;
        }
        char opening = std::string(type) == "object" ? '{' : '[';
        std::vector<int> expected;
        for (int token = 0; token < eos; ++token) {
            auto piece = tok.decode(token);
            auto i = piece.find_first_not_of(" \n\t\r");
            if (i == piece.npos || piece[i] == opening)
                expected.push_back(token);
        }
        require(allowed == expected, "Invalid opening delimiter mask");
        step(tok.encode(" ").at(0));
        require(allowed == expected, "Whitespace evaded opening delimiter");
        step(tok.encode(std::string(1, opening)).at(0));
        require(allowed.empty(), "Container contents were constrained");
    }
    // In a mixed list, even a name sharing a long prefix with a strict
    // function must remain freely selectable. Exercise both call orders.
    tools[0]["function"]["parameters"]["properties"]["url"]["type"] = "string";
    constrain_tools(job, tok, tools, {"lookup"}, false);
    for (int round = 0; round < 2; ++round) {
        for (int id : tok.encode("<tool_call>\n<function=lookup_url>\n<parameter=extra>\n\n"
                                 "</parameter>\n</function>\n</tool_call>", true)) {
            step(id);
            require(allowed.empty(), "Best-effort tool inherited a strict mask");
        }
        for (int id : tok.encode("<tool_call>\n<function=lookup>\n", true)) {
            require(allowed.empty(), "Strict tool biased name selection");
            step(id);
        }
        require(!allowed.empty(), "Mixed list lost strict parameter guidance");
        for (int id : tok.encode("<parameter=url>\n\n</parameter>\n<parameter=__labels__>\n\n"
                                 "</parameter>\n</function>\n</tool_call>", true))
            step(id);
        require(allowed.empty(), "Strict mask leaked into next call");
    }
}
static void check_presets() {
    auto check = [](const char *json, const char *fallback, const char *expected) {
        Json body = Json::parse(json);
        auto effort = request_effort(body, fallback);
        require(effort == expected, "Unexpected reasoning mode");
        auto s = request_sampling(body, effort != "off");
        bool direct = effort == "off";
        require(s.temperature == (direct ? .7f : 1.f) && s.top_p == (direct ? .8f : .95f) &&
                    s.top_k == 20 && s.min_p == 0 && s.presence == (direct ? 1.5f : 0.f) &&
                    s.repetition == 1 && s.frequency == 0,
                "Incorrect mode-specific sampling defaults");
    };
    check("{}", "off", "off");
    check("{}", "xhigh", "xhigh");
    check(R"({"reasoning_effort":"low"})", "off", "low");
    check(R"({"reasoning_effort":null,"temperature":null,"presence_penalty":null})", "off", "off");
    check(R"({"reasoning":{"effort":"none"}})", "high", "off");
    check(R"({"reasoning":{"effort":"medium"}})", "off", "high");
    check(R"({"thinking":{"type":"disabled"}})", "xhigh", "off");
    check(R"({"thinking":{"type":"enabled"}})", "off", "high");
    check(R"({"enable_thinking":false})", "low", "off");
    check(R"({"chat_template_kwargs":{"enable_thinking":true}})", "off", "high");
    check(R"({"chat_template_kwargs":{"reasoning_effort":"off"}})", "xhigh", "off");
    check(R"({"sampling_params":{"enable_thinking":false}})", "high", "off");
    auto a = request_sampling({{"temperature", 0}, {"presence_penalty", 0}}, false);
    require(a.temperature == 0 && a.presence == 0 && a.top_p == .8f && a.top_k == 20,
            "Explicit zeros must override just their own fields");
    auto b = request_sampling({{"top_p", .42}, {"top_k", 0}, {"min_p", .1},
                               {"frequency_penalty", -.2}, {"repetition_penalty", 1.1}},
                              true);
    require(b.temperature == 1 && b.top_p == .42f && b.top_k == vocab && b.min_p == .1f &&
                b.presence == 0 && b.frequency == -.2f && b.repetition == 1.1f,
            "Partial sampling overrides");
    for (double invalid : {-.1, 1.1}) {
        bool rejected = false;
        try {
            request_sampling({{"min_p", invalid}}, true);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "Invalid min-p accepted");
    }
}

// Run the synthetic cases in tests/api_audit.py against the same parser and
// output path as the assertions below. No HTTP listener or provider access.
static void audit(Api &api, Backend &backend, Stream &stream, const Tokenizer &tok) {
    // When a grammar masks the scripted token (including EOS), give the
    // model alternatives to close strings and containers. A uniform tie
    // across the entire vocabulary can otherwise extend a string forever.
    for (auto piece : {"\"", "}", "]"})
        backend.alternatives.push_back(tok.encode(piece).at(0));
    int lookups = 0;
    api.search = [&](const std::string &) {
        ++lookups;
        backend.reply = tok.encode("synthetic answer");
        return Json::array({{{"title", "fixture"}, {"url", "https://example.org/"},
                             {"description", "sample"}}});
    };
    std::string line;
    while (std::getline(std::cin, line)) {
        auto task = nlohmann::ordered_json::parse(line);
        stream.begin();
        lookups = 0;
        backend.reply = tok.encode(task.value("reply", "hello"), true);
        auto &body = task.at("body");
        auto tools = body.value("tools", nlohmann::ordered_json(nullptr));
        body.erase("tools");
        Json result;
        try {
            auto response = api.handle("POST /v1/" + task.at("route").get<std::string>(), Json(body),
                                       stream, std::move(tools));
            result = {{"result", response}};
        } catch (const ToolError &e) {
            result = {{"error", ToolError::codes[e.kind]}};
        } catch (const RequestError &e) {
            result = {{"error", RequestError::details[e.kind].code}};
        }
        result.update(Json{{"events", stream.events}, {"lookups", lookups}, {"done", stream.done}});
        std::cout << result.dump() << std::endl;
    }
}

int main(int argc, char **argv) {
    check_presets();
    bool run_audit = argc == 3 && std::string(argv[2]) == "--audit";
    require(argc == 2 || run_audit, "Specify the checkpoint config and optionally --audit");
    Tokenizer tok(toml::parse_file(argv[1])["model"].value<std::string>().value());
    Backend backend;
    Scheduler scheduler(backend, 8, false);
    Stream stream;
    Settings settings;
    settings.search = true;
    settings.aliases = {"alias"};
    Api api{settings, tok, scheduler, nullptr};
    if (run_audit) {
        audit(api, backend, stream, tok);
        return 0;
    }
    check_tool_syntax(tok);
    require(api.handle("GET /server_info", {}, stream).at("draft_vocab") == "adaptive",
            "Default draft vocabulary");
    require(api.handle("GET /server_info", {}, stream).at("engram_format") == "bf16",
            "Default engram format");
    settings.fp8_engrams = true;
    settings.host_rows = 8192;
    scheduler.stats.hot_automatic = true;
    scheduler.stats.device_rows = 1024;
    scheduler.stats.hot_extra[1] = 128;
    auto info = api.handle("GET /server_info", {}, stream);
    require(info.at("engram_hot_auto") == true && info.at("engram_device_rows") == 1024 &&
                info.at("engram_hot_extra_mib") == Json::array({0, 128}), "Dynamic GPU cache reporting");
    require(info.at("engram_format") == "fp8" && info.at("engram_host_capacity_rows") == 8192,
            "Packed engram configuration");
    settings.fp8_engrams = false;
    settings.host_rows = 0;
    {
        Json req = {{"input_ids", std::vector<int>(83, 1000)},
                    {"sampling_params", {{"max_new_tokens", 1}, {"temperature", 0}}}};
        auto hits = [&]() {
            return api.handle("POST /generate", req, stream)["meta_info"]["cached_tokens"].get<int>();
        };
        require(hits() == 0 && hits() == 0, "Private default");
        settings.prefix_cache = true;
        require(hits() == 0 && hits() == 82, "Automatic reuse or partial tail");
        req["cache_salt"] = "shared:";
        require(hits() == 0 && hits() == 82, "Explicit namespace collided");
        req["cache_salt"] = "";
        require(hits() == 0 && hits() == 0, "Explicit bypass");
        req.erase("cache_salt");
        require(hits() == 82, "Bypass evicted unrelated scope");
        settings.prefix_cache = false;
        require(hits() == 0, "Disabled automatic namespace");
        auto metrics = api.handle("GET /metrics", {}, stream).get<std::string>();
        require(metrics.find("cordite_cached_tokens_total 246\n") != std::string::npos &&
                    metrics.find("cordite_prefix_cache_hits_total 3\n") != std::string::npos &&
                    metrics.find("cordite_prefix_cache_misses_total 2\n") != std::string::npos &&
                    metrics.find("cordite_prefix_cache_bypasses_total 5\n") != std::string::npos &&
                    metrics.find("cordite_prompt_tokens_total 830\n") != std::string::npos &&
                    metrics.find("cordite_generated_tokens_total 10\n") != std::string::npos &&
                    metrics.find("cordite_decode_tokens_total 0\n") != std::string::npos,
                "Cache accounting or first-token counts");
    }
    for (auto mode : {"full", "adaptive", "103k", "70k", "prompt", "invalid"}) {
        Json request = {{"input_ids", {1, 2}},
                        {"sampling_params", {{"draft_vocab", mode}, {"max_new_tokens", 1}}}};
        for (bool enabled : {false, true}) {
            settings.draft_vocab = enabled ? DraftVocab::adaptive : DraftVocab::full;
            bool ok = false;
            try {
                api.handle("POST /generate", request, stream);
                ok = true;
            } catch (const RequestError &e) {
                require(e.kind == RequestError::sampling, "Unexpected draft mode error");
            }
            require(ok == (std::string(mode) == "full" ||
                           (enabled && std::string(mode) != "invalid")), "Draft mode validation");
        }
    }
    settings.draft_vocab = DraftVocab::adaptive;

    {
        Json params = {{"max_new_tokens", 1}, {"history_copy", true}, {"prompt_lookup", true}};
        bool rejected = false;
        try {
            api.handle("POST /generate", {{"input_ids", {1, 2}}, {"sampling_params", params}}, stream);
        } catch (const RequestError &e) {
            rejected = e.kind == RequestError::sampling;
        }
        require(rejected, "Conflicting copy policies");
    }
    int searches = 0;
    api.search = [&](const std::string &q) {
        require(q == "example", "Unexpected search");
        searches++;
        backend.reply = tok.encode("</think>mocked", true);
        return Json::array({{{"title", "synthetic"}, {"url", "https://example.org/"},
                             {"description", "internal snippet"}}});
    };
    const std::string chat = "POST /v1/chat/completions";
    auto ask = Json::parse(
        R"({"model":"alias","messages":[{"role":"user","content":"test"}],"temperature":0,"max_tokens":192,"stream":true})");
    {
        settings.prefix_cache = true;
        auto request = ask;
        request["max_tokens"] = 1;
        auto cached = [&](const std::string &topic) {
            request["messages"][0]["content"] = topic + std::string(1024, 'x');
            auto usage = api.handle(chat, request, stream).at("usage");
            require(stream.events.back().at("usage") == usage, "Missing streaming cache usage");
            return usage.at("prompt_tokens_details").at("cached_tokens").get<int>();
        };
        require(cached("alpha") == 0 && cached("beta") == 0 &&
                    cached("alpha") > 0 && cached("beta") > 0,
                "Automatic cache reuse across streaming chats");
        settings.prefix_cache = false;
    }
    auto alt = ask;
    alt["model"] = "provider/custom:latest";
    alt.erase("max_tokens");
    alt["stream"] = false;
    backend.reply = tok.encode("one two three");
    auto no_limit = api.handle(chat, alt, stream);
    require(no_limit.at("choices")[0].at("finish_reason") == "stop" &&
                no_limit.at("usage").at("completion_tokens") == backend.reply.size() + 1,
            "Omitted limit must allow natural completion");
    for (auto field : {"max_tokens", "max_new_tokens", "max_completion_tokens", "max_output_tokens"}) {
        auto limited = alt;
        limited[field] = 2;
        auto response = api.handle(chat, limited, stream);
        require(response["choices"][0]["finish_reason"] == "length" &&
                    response["usage"]["completion_tokens"] == 2,
                "Explicit output limit ignored");
    }
    alt["max_tokens"] = 1;
    auto aliased = api.handle(chat, alt, stream);
    require(aliased.at("model") == alt.at("model") && aliased.at("usage").at("completion_tokens") == 1,
            "Model alias or explicit budget mismatch");
    auto usage = aliased.at("usage");
    require(usage.at("prefill_tokens_per_second") > 0 && usage.at("decode_tokens_per_second") == 0 &&
                usage.at("completion_tokens_per_second") == 0 && usage.at("time_to_first_token") > 0,
            "One-token timings");
    alt["max_tokens"] = 2;
    require(api.handle(chat, alt, stream).at("usage").at("completion_tokens") == 2, "Budget override");
    auto discovery = api.handle("GET /v1/models", {}, stream);
    std::set<std::string> names;
    for (const auto &item : discovery.at("data")) {
        auto id = item.at("id").get<std::string>();
        names.insert(id);
        require(item == api.handle("GET /v1/models/" + id, {}, stream) &&
                    item.at("object") == "model" && item.at("owned_by") == "local" &&
                    item.at("context_length") == limit && item.at("max_model_len") == limit &&
                    item.at("meta").at("n_ctx") == limit && item.at("supports_vision") == false &&
                    item.at("capabilities").at("vision") == false &&
                    item.at("architecture").at("input_modalities") == Json::array({"text"}),
                "Text model discovery disagrees with retrieval");
    }
    require(names == std::set<std::string>{settings.model, "alias"} &&
                api.handle("GET /server_info", {}, stream).at("accept_any_model_name") == true,
            "An unlisted request must not change model discovery");
    {
        struct TestVision : Vision {
            Image encode(const std::string &) override { throw std::runtime_error("Unexpected image"); }
        } vision;
        auto config = settings;
        config.extended = true;
        config.aliases = {"provider/custom:latest"};
        Api multimodal{config, tok, scheduler, &vision};
        auto list = multimodal.handle("GET /v1/models", {}, stream);
        auto card = multimodal.handle("GET /v1/models/provider%2Fcustom%3Alatest", {}, stream);
        require(card == list.at("data").front() && list.at("has_more") == false &&
                    list.at("first_id") == config.aliases.front() && list.at("last_id") == config.model &&
                    card == multimodal.handle("GET /v1/models/provider/custom:latest", {}, stream) &&
                    card.at("context_length") == long_limit && card.at("max_model_len") == long_limit &&
                    card.at("meta").at("n_ctx") == long_limit && card.at("supports_vision") == true &&
                    card.at("capabilities").at("vision") == true && card.at("capabilities").at("tools") == true &&
                    card.at("architecture").at("input_modalities") == Json::array({"text", "image"}) &&
                    card.at("architecture").at("output_modalities") == Json::array({"text"}),
                "Vision or long-context model discovery mismatch");
        for (auto path : {"unknown", "", "bad%", "%gg", "provider%252Fcustom:latest"})
            require(multimodal.handle(std::string("GET /v1/models/") + path, {}, stream).is_null(),
                    "Discovery must only retrieve advertised models");
    }
    settings.accept_any_model_name = false;
    bool unknown = false;
    try {
        api.handle(chat, alt, stream);
    } catch (const std::runtime_error &e) {
        unknown = std::string(e.what()) == "Unknown model";
    }
    require(unknown && api.handle("GET /v1/models", {}, stream) == discovery &&
                api.handle("GET /server_info", {}, stream).at("accept_any_model_name") == false,
            "Strict model matching must reject unlisted names and preserve discovery");
    alt.erase("model");
    require(api.handle(chat, alt, stream).at("model") == settings.model,
            "Missing model must select the configured name");
    backend.reply = tok.encode("hello<think>hidden</think>🐈 stop and tail", true);
    ask["stop"] = " stop";
    auto response = api.handle(chat, ask, stream);
    require(response["choices"][0]["message"]["content"] == "hello🐈", "Reasoning or stop leak");
    std::string answer;
    require(stream.events.back()["choices"].empty() &&
                stream.events.back()["usage"] == response["usage"] &&
                response["usage"]["decode_tokens_per_second"] > 0,
            "Default streaming usage");
    for (auto &event : stream.events)
        if (!event["choices"].empty())
            answer += event["choices"][0]["delta"].value("content", "");
    require(answer == "hello🐈", "Streaming text mismatch");
    ask["stream_options"] = {{"include_usage", false}};
    api.handle(chat, ask, stream);
    for (const auto &event : stream.events)
        require(!event.contains("usage"), "Stream usage opt-out");
    ask.erase("stop");
    ask["reasoning_effort"] = "high";
    backend.reply = tok.encode("first</think>visible<think>second", true);
    auto msg = api.handle(chat, ask, stream)["choices"][0]["message"];
    require(msg["content"] == "visible" && msg["reasoning_content"] == "firstsecond",
            "Thinking boundary");
    ask.erase("reasoning_effort");
    auto fn = Json::parse(
        R"({"type":"function","function":{"name":"web_search","parameters":{"type":"object","properties":{"query":{"type":"string"},"n":{"type":"integer"}}}}})");
    ask["tools"] = Json::array({fn});
    {
        auto follow = ask;
        follow["reasoning_effort"] = "xhigh";
        follow["messages"].push_back({{"role", "assistant"}, {"content", "Paris."}});
        follow["messages"].push_back({{"role", "user"}, {"content", "And Italy?"}});
        auto &previous = follow["messages"].at(1);
        backend.reply = tok.encode("new</think>Rome", true);
        auto prompt = [&]() {
            auto answer = api.handle(chat, follow, stream);
            auto &m = answer.at("choices").at(0).at("message");
            require(m.at("reasoning_content") == "new" && m.at("content") == "Rome",
                    "Prior thought leaked into new answer");
            return backend.prompt;
        };
        auto empty = prompt();
        previous["reasoning"] = "old thought";
        auto replayed = prompt();
        require(empty != replayed && replayed.back() == think_open, "Dropped historical reasoning");
        previous["reasoning"] = "ignored";
        previous["reasoning_content"] = "old thought";
        require(prompt() == replayed, "Reasoning field precedence");
        previous["reasoning_content"] = Json::parse(R"(["old ",{"type":"text","text":"thought"}])");
        require(prompt() == replayed, "Split reasoning parts changed history");
        previous["reasoning_content"] = nullptr;
        require(prompt() == empty, "Explicit empty history changed");
    }
    std::string body = "<tool_call>\n<function=web_search>\n<parameter=query>\nexample\n</"
                       "parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>";
    backend.reply = tok.encode(body + body, true);
    msg = api.handle(chat, ask, stream)["choices"][0]["message"];
    require(msg["tool_calls"].size() == 2 && !searches, "Local tool dispatch");
    std::vector<std::string> pieces(2);
    for (auto &event : stream.events) {
        auto delta = event["choices"][0]["delta"];
        if (delta.contains("tool_calls"))
            for (auto &call : delta["tool_calls"])
                pieces.at(call["index"].get<int>()) += call["function"]["arguments"].get<std::string>();
    }
    for (auto &p : pieces)
        require(Json::parse(p) == Json{{"query", "example"}, {"n", 3}}, "Typed arguments");
    auto anth = api.handle("POST /v1/messages", ask, stream);
    require(anth["content"].size() == 2 && anth["content"][1]["input"]["n"] == 3 &&
                anth["stop_reason"] == "tool_use" && !searches,
            "Anthropic tool stream");
    {
        auto nullable = ask;
        auto &properties = nullable["tools"][0]["function"]["parameters"]["properties"];
        properties["query"] = Json::parse(R"({"type":["string","null"]})");
        properties["n"] = Json::parse(R"({"anyOf":[{"type":"integer"},{"type":"null"}]})");
        backend.reply = tok.encode(body, true);
        auto reply = api.handle(chat, nullable, stream);
        auto &fn = reply["choices"][0]["message"]["tool_calls"][0]["function"];
        require(Json::parse(fn["arguments"].get<std::string>()) == Json{{"query", "example"}, {"n", 3}},
                "Optional argument lost its type");
    }
    {
        auto stopped = ask;
        stopped["stop_token_ids"] = Json::array({call_end});
        const Json expected = {{"query", "blue \"kite\" 🐈"}, {"n", 3}};
        auto single = body;
        single.replace(single.find("example"), 7, expected["query"].get<std::string>());
        backend.reply = tok.encode(single, true);
        auto r = api.handle(chat, stopped, stream);
        auto &choice = r.at("choices").at(0);
        auto &call = choice.at("message").at("tool_calls").at(0);
        require(choice.at("finish_reason") == "tool_calls" &&
                    Json::parse(call.at("function").at("arguments").get<std::string>()) == expected,
                "Consumed tool delimiter lost the call");
        int deltas = 0;
        for (auto &event : stream.events) {
            if (event.at("choices").empty())
                continue;
            auto &delta = event.at("choices").at(0).at("delta");
            if (delta.contains("tool_calls")) {
                const auto &part = delta.at("tool_calls").at(0);
                require(part.at("function") == call.at("function") && part.at("id") == call.at("id"),
                        "Partial arguments in Chat stream");
                ++deltas;
            }
        }
        require(deltas == 1, "Missing or repeated tool call");
        auto message = api.handle("POST /v1/messages", stopped, stream);
        require(message.at("content").at(0).at("input") == expected, "Messages stopped tool call");
        stopped["input"] = stopped.at("messages");
        stopped.erase("messages");
        auto response = api.handle("POST /v1/responses", stopped, stream);
        auto &item = response.at("output").at(0);
        require(item.at("status") == "completed" &&
                    Json::parse(item.at("arguments").get<std::string>()) == expected && !searches,
                "Responses stopped tool call");
    }
    Json input = {{"input", "search me"},
                  {"temperature", 0},
                  {"stream", true},
                  {"tools", Json::array({{{"type", "web_search"}}})}};
    std::string search_body = "<tool_call>\n<function=web_search>\n<parameter=query>\nexample\n"
                              "</parameter>\n</function>\n</tool_call>";
    backend.reply = tok.encode(search_body, true);
    auto result = api.handle("POST /v1/responses", input, stream);
    require(searches == 1 && result["output"].back()["content"][0]["text"] == "mocked",
            "Built-in search failed");
    require(stream.events.back()["type"] == "response.completed" &&
                stream.events.back().at("response").at("usage") == result.at("usage") &&
                result["usage"]["output_tokens"] > int(backend.reply.size()) &&
                result["usage"]["decode_tokens_per_second"] > 0,
            "Responses stream and search pass accounting");
    // The type and endpoint must agree before any model work or lookup.
    const std::string responses = "POST /v1/responses", messages = "POST /v1/messages";
    auto preview = input;
    preview["tools"][0]["type"] = "web_search_preview";
    auto basic = ask;
    basic["tools"] = Json::parse(R"([{"type":"web_search_20250305","name":"web_search","max_uses":1}])");
    backend.reply = tok.encode(search_body, true);
    api.handle(responses, preview, stream);
    require(searches == 2, "Responses preview lookup");
    backend.reply = tok.encode(search_body, true);
    api.handle("POST /v1/messages/count_tokens", basic, stream);
    require(searches == 2, "Token counting performed a lookup");
    auto searched = api.handle(messages, basic, stream);
    require(searches == 3 && searched["content"][0]["type"] == "server_tool_use" &&
                searched["content"][1]["type"] == "web_search_tool_result" &&
                searched["content"][2]["text"] == "mocked", "Messages lookup");
    auto none = input;
    none["tool_choice"] = "none";
    backend.reply = tok.encode("no lookup");
    api.handle(responses, none, stream);
    require(searches == 3, "Disabled tool choice allowed search");
    int search_rejections = 0;
    auto unsupported = [&](const std::string &route, Json request) {
        auto admissions = scheduler.stats.requests.load();
        bool rejected = false;
        try {
            api.handle(route, request, stream);
        } catch (const ToolError &error) {
            rejected = error.kind == ToolError::search;
        }
        require(rejected && searches == 3 && scheduler.stats.requests == admissions,
                "Unsupported search reached generation or lookup");
        ++search_rejections;
    };
    auto wrong = basic;
    wrong["input"] = "synthetic";
    unsupported(responses, wrong);
    unsupported(chat, basic);
    for (const auto &tool : {input["tools"], preview["tools"]}) {
        wrong["tools"] = tool;
        unsupported(messages, wrong);
        unsupported(chat, wrong);
    }
    unsupported("POST /generate", {{"text", "test"}, {"tools", input["tools"]}});
    unsupported("POST /v1/completions", {{"prompt", "test"}, {"tools", input["tools"]}});
    auto options = ask;
    options["web_search_options"] = Json::object();
    unsupported(chat, options);
    auto offline = input;
    offline["tools"][0]["external_web_access"] = false;
    unsupported(responses, offline);
    auto forced = basic;
    forced["tool_choice"] = {{"type", "tool"}, {"name", "web_search"}};
    for (auto key : {"allowed_domains", "blocked_domains"}) {
        auto filtered = forced;
        filtered["tools"][0][key] = Json::array({"example.org"});
        unsupported(messages, filtered);
    }
    auto no_uses = forced;
    no_uses["tools"][0]["max_uses"] = 0;
    unsupported(messages, no_uses);
    settings.search = false;
    unsupported(messages, forced);
    unsupported(responses, input);
    unsupported(messages, basic);
    // An ordinary client function still works with the provider disabled.
    auto client = ask;
    client["tools"][0]["function"]["name"] = "search_web";
    search_body.replace(search_body.find("web_search"), 10, "search_web");
    backend.reply = tok.encode(search_body, true);
    auto returned = api.handle(chat, client, stream);
    require(searches == 3 &&
                returned["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "search_web",
            "A client search function must remain client-side");
    settings.search = true;
    // Inject invalid completions directly to test the independent output
    // validator, including mistakes the normal decoder would prevent.
    static std::vector<std::set<std::string>> guided_calls;
    api.guide_tools = [](Job &, const Tokenizer &, const Json &, const std::set<std::string> &names,
                         bool) { guided_calls.push_back(names); };
    const std::string empty_call = "<tool_call>\n<function=web_search>\n</function>\n</tool_call>";
    const std::string wrong_type = "<tool_call>\n<function=web_search>\n<parameter=query>example"
                                   "</parameter>\n<parameter=n>\nfalse\n"
                                   "</parameter>\n</function>\n</tool_call>";
    auto required = ask;
    auto &definition = required["tools"][0]["function"];
    definition["parameters"]["required"] = Json::array({"query", "n"});
    definition["parameters"]["additionalProperties"] = false;
    // Best-effort client calls can be incomplete according to the schema, but
    // the complete argument object must still reach the client in one delta.
    backend.reply = tok.encode(empty_call + wrong_type, true);
    auto best = api.handle(chat, required, stream);
    auto &passed = best.at("choices")[0].at("message").at("tool_calls");
    require(passed.size() == 2 && passed[0]["function"]["arguments"] == "{}" &&
                Json::parse(passed[1]["function"]["arguments"].get<std::string>()) ==
                    Json{{"n", false}, {"query", "example"}} && searches == 3,
            "Client should validate generated arguments");
    int deltas = 0;
    for (auto &event : stream.events)
        if (!event["choices"].empty() && event["choices"][0]["delta"].contains("tool_calls")) {
            auto &call = event["choices"][0]["delta"]["tool_calls"][0];
            require(call["function"] == passed.at(deltas++)["function"], "Client stream mismatch");
        }
    require(deltas == 2, "Expected two complete deltas");
    require(guided_calls.empty(), "Chat default changed sampling");
    definition["strict"] = false;
    api.handle(chat, required, stream);
    require(guided_calls.empty(), "Explicit best effort changed sampling");
    definition["strict"] = true;
    backend.reply = tok.encode(body, true);
    api.handle(chat, required, stream);
    require(guided_calls == std::vector<std::set<std::string>>{{"web_search"}},
            "Chat strict guidance missing");
    auto reject = [&](const Json &request, const std::string &bad, ToolError::Kind reason) {
        backend.reply = tok.encode(bad, true);
        bool rejected = false;
        try {
            api.handle(chat, request, stream);
        } catch (const ToolError &error) {
            rejected = error.kind == reason;
        }
        require(rejected, std::string("Expected error ") + ToolError::codes[reason]);
        for (auto &event : stream.events)
            require(!event.at("choices").at(0).at("delta").contains("tool_calls"),
                    "Exposed partial arguments on a failed stream");
    };
    auto truncated = required;
    truncated["max_tokens"] = tok.encode(body, true).size() - 1;
    reject(truncated, body, ToolError::truncated);
    reject(required, body.substr(0, body.find("</tool_call>")), ToolError::incomplete);
    reject(required, "<tool_call>\n<function=web_search>\n", ToolError::incomplete);
    reject(required, wrong_type, ToolError::type);
    reject(required, "<tool_call>\n<function=unknown>\n</function>\n</tool_call>", ToolError::unknown);
    reject(required, "<tool_call>\n<function=web_search>\n</tool_call>", ToolError::malformed);
    reject(required, empty_call, ToolError::missing);
    auto invalid = required;
    invalid["tools"][0]["function"]["parameters"].erase("additionalProperties");
    auto admissions = scheduler.stats.requests.load();
    stream.events.clear();
    reject(invalid, body, ToolError::schema);
    require(scheduler.stats.requests == admissions, "Invalid strict schema reached generation");
    reject(required, "<tool_call>\n<function=web_search>\n<parameter=n>1</parameter>\n"
                "<parameter=n>2</parameter>\n</function>\n</tool_call>", ToolError::duplicate);
    auto broken = ask;
    broken["messages"].push_back(Json::parse(
        R"({"role":"assistant","tool_calls":[{"function":{"name":"web_search","arguments":"{"}}]})"));
    broken["messages"].push_back({{"role", "user"}, {"content", "continue"}});
    reject(broken, body, ToolError::history);
    auto forced_client = ask;
    forced_client["tool_choice"] = {{"type", "tool"}, {"name", "web_search"}};
    stream.events.clear();
    reject(forced_client, body, ToolError::choice);
    auto metrics = api.handle("GET /metrics", {}, stream).get<std::string>();
    for (int i = 0; i < ToolError::count; ++i) {
        int count = i == ToolError::search ? search_rejections : i == ToolError::incomplete ? 2 : 1;
        require(metrics.find(std::string("cordite_") + ToolError::codes[i] + "_errors_total " +
                             std::to_string(count) + "\n") !=
                    std::string::npos,
                "Missing tool error counter");
    }
    // Check strictness per protocol and per tool, including mixed tool lists.
    auto repeated_close = body;
    repeated_close.insert(repeated_close.find("</function>"), "</function> \r\n\t");
    reject(required, repeated_close, ToolError::malformed);
    for (auto route : {responses, messages}) {
        backend.reply = tok.encode(repeated_close, true);
        try {
            api.handle(route, route == responses ? input : basic, stream);
            require(false, "Built-in search accepted a repeated closing tag");
        } catch (const ToolError &e) {
            require(e.kind == ToolError::malformed && searches == 3,
                    "Malformed built-in search reached dispatch or changed error");
        }
    }
    auto missing = [&](const std::string &route, const Json &request) {
        backend.reply = tok.encode(empty_call, true);
        try {
            api.handle(route, request, stream);
        } catch (const ToolError &e) {
            if (e.kind != ToolError::missing)
                throw;
            return true;
        }
        return false;
    };
    guided_calls.clear();
    require(missing(responses, input) && missing(messages, basic) && searches == 3,
            "Built-in tools require a query before dispatch");
    require(guided_calls.empty(), "Built-in validation changed sampling");
    auto flat = input;
    flat["tools"][0] = {{"name", "web_search"}, {"type", "function"},
                        {"parameters", fn["function"]["parameters"]}};
    require(!missing(responses, flat), "Responses implicitly required optional fields");
    const auto original_prompt = backend.prompt;
    flat["tools"][0]["strict"] = false;
    require(!missing(responses, flat) && backend.prompt == original_prompt,
            "Responses changed the schema or validation when strict was omitted");
    flat["tools"][0].erase("strict");
    flat["tools"][0]["parameters"]["properties"]["query"]["pattern"] = "abc";
    require(!missing(responses, flat), "Best effort rejected an unsupported constraint");
    require(guided_calls.empty(), "Responses applied an implicit sampler constraint");
    flat["tools"][0]["parameters"] = definition["parameters"];
    flat["tools"][0]["strict"] = true;
    require(missing(responses, flat) && guided_calls == std::vector<std::set<std::string>>{{"web_search"}},
            "Responses ignored explicit strict guidance");
    guided_calls.clear();
    auto anthropic = basic;
    anthropic["tools"][0] = {{"name", "web_search"}, {"input_schema", definition["parameters"]}};
    require(!missing(messages, anthropic), "Messages defaulted to strict");
    anthropic["tools"][0]["strict"] = false;
    require(!missing(messages, anthropic) && guided_calls.empty(), "Messages changed best-effort sampling");
    // Preserve schema-invalid calls as data. Unrepresentable calls must
    // survive as ordinary text, including both delimiters if present.
    auto loose = flat;
    loose["tools"][0].erase("strict");
    const std::string unknown_call = "<tool_call>\n<function=unknown>\n</function>\n</tool_call>";
    const std::string duplicate = "<tool_call>\n<function=web_search>\n<parameter=n>1</parameter>\n"
                                  "<parameter=n>2</parameter>\n</function>\n</tool_call>";
    const std::string malformed = "<tool_call>\n<function=web_search>\n</tool_call>";
    const std::string unfinished = body.substr(0, body.find("</tool_call>"));
    const std::string nested = "<tool_call>\n<function=web_search>\n" + body + "</tool_call>";
    for (auto route : {chat, responses, messages}) {
        auto request = route == chat ? ask : route == messages ? anthropic : loose;
        for (bool streaming : {false, true}) {
            request["stream"] = streaming;
            backend.reply = tok.encode(empty_call + wrong_type, true);
            auto r = api.handle(route, request, stream);
            auto args = [&](int i) {
                if (route == messages)
                    return r.at("content").at(i).at("input");
                auto &f = route == chat ? r.at("choices").at(0).at("message").at("tool_calls").at(i).at("function")
                                        : r.at("output").at(i);
                return Json::parse(f.at("arguments").get<std::string>());
            };
            require(args(0) == Json::object() && args(1) == Json{{"n", false}, {"query", "example"}},
                    "Best-effort output was changed");
            backend.reply = tok.encode(repeated_close, true);
            r = api.handle(route, request, stream);
            require(args(0) == Json{{"n", 3}, {"query", "example"}} && searches == 3,
                    "Redundant function close changed client arguments or dispatched a search");
            for (auto &raw : {unknown_call, duplicate, malformed, unfinished, nested}) {
                backend.reply = tok.encode(raw, true);
                auto result = api.handle(route, request, stream);
                if (route == chat) {
                    auto &m = result["choices"][0]["message"];
                    require(!m.contains("tool_calls") && m["content"] == raw, "Lost Chat tool markup");
                } else if (route == messages)
                    require(result.at("content").size() == 1 && result["content"][0]["text"] == raw,
                            "Lost Messages tool markup");
                else
                    require(result.at("output").size() == 1 && result["output"][0]["content"][0]["text"] == raw,
                            "Lost Responses tool markup");
                if (streaming) {
                    std::string text;
                    for (auto &event : stream.events) {
                        if (route == chat && !event.at("choices").empty()) {
                            auto &delta = event["choices"][0]["delta"];
                            require(!delta.contains("tool_calls"), "Invalid Chat tool delta");
                            text += delta.value("content", "");
                        } else if (route == messages && event.at("type") == "content_block_delta") {
                            text += event.at("delta").at("text").get<std::string>();
                        } else if (route == responses && event.at("type") == "response.output_text.delta")
                            text += event.at("delta").get<std::string>();
                    }
                    require(text == raw, "Stream lost raw tool markup");
                }
            }
        }
    }
    auto capped = ask;
    capped["max_tokens"] = tok.encode(body, true).size() - 1;
    backend.reply = tok.encode(body, true);
    auto partial = api.handle(chat, capped, stream).at("choices").at(0);
    require(partial["finish_reason"] == "length" && partial["message"]["content"] == unfinished &&
                !partial["message"].contains("tool_calls"), "Truncation lost generated text");
    auto disabled = ask;
    disabled["tool_choice"] = "none";
    require(api.handle(chat, disabled, stream)["choices"][0]["message"]["content"] == body,
            "Disabled tool call became executable or lost markup");
    require(searches == 3 && guided_calls.empty(), "Best effort enabled execution or guidance");
    anthropic["tools"][0]["strict"] = true;
    require(missing(messages, anthropic) && guided_calls == std::vector<std::set<std::string>>{{"web_search"}},
            "Messages ignored strict");
    guided_calls.clear();
    client["tools"][0]["function"]["parameters"]["required"] = Json::array({"query"});
    client["tools"].push_back(required["tools"][0]);
    backend.reply = tok.encode("<tool_call>\n<function=search_web>\n</function>\n</tool_call>" + body, true);
    require(api.handle(chat, client, stream)["choices"][0]["message"]["tool_calls"].size() == 2 &&
                searches == 3, "Client functions shared validation policy or enabled lookup");
    require(guided_calls == std::vector<std::set<std::string>>{{"web_search"}},
            "Mixed list guided a best-effort tool");
    auto broken_client = duplicate;
    broken_client.replace(broken_client.find("web_search"), 10, "search_web");
    backend.reply = tok.encode(broken_client + body, true);
    auto mixed = api.handle(chat, client, stream).at("choices").at(0).at("message");
    require(mixed.at("content") == broken_client && mixed.at("tool_calls").size() == 1 &&
                mixed.at("tool_calls")[0]["function"]["name"] == "web_search",
            "Mixed list lost a literal call or a following strict call");
    reject(client, duplicate, ToolError::duplicate);
    // Preserve leading underscores even at token boundaries. Do not guess a
    // different property when a model misspells a client-defined label.
    auto labeled = ask;
    auto &fetch = labeled["tools"][0]["function"];
    fetch["name"] = "fetch_url";
    fetch["parameters"] = Json::parse(R"({
        "type":"object","additionalProperties":false,"required":["url","__labels__"],
        "properties":{"url":{"type":"string"},"__labels__":{
            "type":"object","additionalProperties":false,"required":["running","completed"],
            "properties":{"running":{"type":"string"},"completed":{"type":"string"}}
        }}
    })");
    std::string labeled_call =
        "<tool_call>\n<function=fetch_url>\n<parameter=url>\nhttps://example.org/\n</parameter>\n"
        "<parameter=__labels__>\n{\"running\":\"Reading\",\"completed\":\"Read\"}\n"
        "</parameter>\n</function>\n</tool_call>";
    auto misspelled = labeled_call;
    misspelled.erase(misspelled.find("__labels__"), 2);
    backend.reply = tok.encode(labeled_call + misspelled, true);
    const auto result_calls = api.handle(chat, labeled, stream)["choices"][0]["message"]["tool_calls"];
    auto decoded = [&](int i) {
        return Json::parse(result_calls.at(i).at("function").at("arguments").get<std::string>());
    };
    require(decoded(0).at("__labels__").at("completed") == "Read" &&
                decoded(1).contains("labels__") && !decoded(1).contains("__labels__") &&
                decoded(1).at("url") == "https://example.org/" && searches == 3,
            "Client argument names changed during parsing");
    fetch["strict"] = true;
    backend.reply = tok.encode(labeled_call, true);
    api.handle(chat, labeled, stream);
    reject(labeled, misspelled, ToolError::missing);
    auto extra = labeled_call;
    extra.insert(extra.find("Reading") + 7, "\",\"unexpected\":\"extra");
    reject(labeled, extra, ToolError::type);
    api.guide_tools = constrain_tools;
    // A single BPE piece can contain both newlines around an empty string.
    auto blank = body;
    blank.erase(blank.find("example"), 7);
    for (auto strict : {false, true}) {
        definition["strict"] = strict;
        backend.reply = tok.encode(blank, true);
        auto r = api.handle(chat, required, stream);
        auto arguments = r.at("choices")[0].at("message").at("tool_calls")[0]["function"]["arguments"];
        require(Json::parse(arguments.get<std::string>()) == Json{{"query", ""}, {"n", 3}},
                "An empty string must survive both strict and best-effort sampling");
    }
    // Give the incorrect name the highest logit. Only the declared field
    // can follow once the model has chosen the URL first.
    auto wanted = tok.encode(labeled_call, true);
    auto bad = tok.encode(misspelled, true);
    auto diff = std::mismatch(wanted.begin(), wanted.end(), bad.begin(), bad.end());
    require(diff.first != wanted.end() && diff.second != bad.end(), "Expected different label tokens");
    backend.reply = wanted;
    backend.reply[diff.first - wanted.begin()] = *diff.second;
    auto guided = api.handle(chat, labeled, stream);
    auto args = guided["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>();
    require(Json::parse(args) == decoded(0) && args.starts_with(R"({"url":)"),
            "Guidance did not preserve the URL first and keep the declared label");
    auto reverse = labeled_call;
    auto split = reverse.find("<parameter=__labels__>");
    std::rotate(reverse.begin() + reverse.find("<parameter=url>"), reverse.begin() + split,
                reverse.begin() + reverse.find("</function>"));
    backend.reply = tok.encode(reverse + labeled_call, true);
    auto pair = api.handle(chat, labeled, stream)["choices"][0]["message"]["tool_calls"];
    require(pair.size() == 2 &&
                pair[0]["function"]["arguments"].get<std::string>().starts_with(R"({"__labels__":)") &&
                pair[1]["function"]["arguments"] == args && searches == 3,
            "Tool grammar fixed the field order or carried state across calls");
    // Claude Code delegates WebSearch in a separate Messages request. Supply
    // ordered tools separately, just as the HTTP reader does.
    auto web = Json::parse(R"({
        "system":[{"type":"text","text":"Search once and summarize."}],
        "messages":[{"role":"user","content":[{"type":"text","text":"Look up example."}]}],
        "tool_choice":{"type":"tool","name":"web_search"},
        "max_tokens":8000,"temperature":0,"stream":true
    })");
    auto offered = nlohmann::ordered_json::parse(R"([{
        "type":"web_search_20250305","name":"web_search","max_uses":8,
        "allowed_domains":[],"blocked_domains":[]
    }])");
    auto before = scheduler.stats.requests.load();
    require(api.handle(messages + "/count_tokens", web, stream, offered)["input_tokens"] > 0 &&
                searches == 3 && scheduler.stats.requests == before, "Forced lookup during count");
    const auto lookup = tok.encode("<tool_call>\n<function=web_search>\n<parameter=query>\nexample\n"
                                   "</parameter>\n</function>\n</tool_call>", true);
    for (bool streaming : {true, false}) {
        backend.reply = lookup;
        // The mandatory opening control must override a preference for prose.
        backend.reply.front() = tok.encode("hello").front();
        if (!streaming) {
            web["stream"] = false;
            web["tool_choice"] = {{"type", "any"}};
            web["thinking"] = {{"type", "enabled"}};
            backend.reply.insert(backend.reply.begin(), think_close);
        }
        int n = searches;
        auto answer = api.handle(messages, web, stream, offered);
        auto &blocks = answer.at("content");
        const auto &use = blocks.at(0), &results = blocks.at(1);
        require(searches == n + 1 && blocks.size() == 3 && use["type"] == "server_tool_use" &&
                    use["name"] == "web_search" && use["input"] == Json{{"query", "example"}} &&
                    use["id"].get<std::string>().starts_with("srvtoolu_") &&
                    results["type"] == "web_search_tool_result" && results["tool_use_id"] == use["id"] &&
                    results["content"][0]["type"] == "web_search_result" &&
                    results["content"][0]["url"] == "https://example.org/" &&
                    results["content"][0]["title"] == "synthetic" &&
                    answer.dump().find("internal snippet") == std::string::npos &&
                    blocks[2]["text"] == "mocked" && answer["stop_reason"] == "end_turn" &&
                    answer["usage"]["server_tool_use"]["web_search_requests"] == 1 &&
                    answer["usage"]["output_tokens"] > lookup.size(), "Forced Messages search");
        if (streaming) {
            const auto &events = stream.events;
            require(events.at(0)["type"] == "message_start" &&
                        events.at(1)["type"] == "content_block_start" && events[1]["index"] == 0 &&
                        events[1]["content_block"]["type"] == "server_tool_use" &&
                        events[1]["content_block"]["id"] == use["id"] &&
                        events[1]["content_block"]["input"] == Json::object() &&
                        events.at(2)["delta"]["type"] == "input_json_delta" &&
                        Json::parse(events[2]["delta"]["partial_json"].get<std::string>()) == use["input"] &&
                        events.at(3)["type"] == "content_block_stop" && events[3]["index"] == 0 &&
                        events.at(4)["content_block"] == results && events[4]["index"] == 1 &&
                        events.at(5)["type"] == "content_block_stop" && events[5]["index"] == 1 &&
                        events.at(6)["content_block"]["type"] == "text" && events[6]["index"] == 2 &&
                        events[events.size() - 2]["usage"] == answer["usage"] &&
                        events.back()["type"] == "message_stop", "Messages search stream order");
        }
        auto follow = web;
        follow.erase("tool_choice");
        follow["messages"].push_back({{"role", "assistant"}, {"content", blocks}});
        follow["messages"].push_back({{"role", "user"}, {"content", "continue"}});
        backend.reply = tok.encode("done");
        api.handle(messages, follow, stream);
        require(searches == n + 1, "History dispatched a search");
    }
    api.search = [&](const std::string &) -> Json {
        ++searches;
        backend.reply = tok.encode("unavailable");
        throw std::runtime_error("private provider detail");
    };
    web.erase("thinking");
    backend.reply = lookup;
    auto failed = api.handle(messages, web, stream, offered);
    require(searches == 6 && failed["content"][1]["content"]["error_code"] == "unavailable" &&
                failed.dump().find("private provider detail") == std::string::npos,
            "Messages provider error disclosure or retry");
    // Count-only and generation share validation. Neither exception messages
    // nor metrics may contain the rejected values.
    auto plain = Json::parse(R"({"messages":[{"role":"user","content":"test"}]})");
    auto counters = [&] { return api.handle("GET /metrics", {}, stream).get<std::string>(); };
    auto counter = [&](const std::string &key) {
        auto values = counters();
        auto label = "cordite_" + key + " ";
        auto pos = values.find(label);
        require(pos != std::string::npos, "Missing diagnostic counter");
        return std::stoull(values.substr(pos + label.size()));
    };
    auto rejected_request = [&](Json request, RequestError::Kind kind) {
        const auto &detail = RequestError::details[kind];
        const auto key = std::string(detail.code) + "_errors_total";
        auto prior = counter(key);
        auto jobs = scheduler.stats.requests.load();
        try {
            api.handle(messages, request, stream);
            require(false, "Expected request rejection");
        } catch (const RequestError &e) {
            require(e.kind == kind && std::string(e.what()) == detail.message &&
                        std::string(e.what()).find("private-marker") == std::string::npos,
                    "Request error category or privacy mismatch");
        }
        require(scheduler.stats.requests == jobs && counter(key) == prior + 1 &&
                    counters().find("private-marker") == std::string::npos,
                "Invalid request reached generation or counter mismatch");
    };
    auto faulty = plain;
    faulty["thinking"] = "private-marker";
    rejected_request(faulty, RequestError::effort);
    faulty = plain;
    faulty["temperature"] = "private-marker";
    rejected_request(faulty, RequestError::sampling);
    faulty = plain;
    faulty["max_tokens"] = 0;
    rejected_request(faulty, RequestError::output_limit);
    faulty = plain;
    faulty["tools"] = Json::array({{{"type", "private-marker"}}});
    rejected_request(faulty, RequestError::tool_kind);
    faulty = plain;
    faulty["messages"][0]["content"] = Json::array({{{"type", "private-marker"}}});
    rejected_request(faulty, RequestError::user_block);
    faulty["messages"][0]["role"] = "assistant";
    rejected_request(faulty, RequestError::assistant_block);
    faulty["messages"] = Json::array();
    rejected_request(faulty, RequestError::no_turn);
    faulty["system"] = "private-marker";
    rejected_request(faulty, RequestError::no_turn);
    faulty["messages"].push_back({{"role", "other"}, {"content", "private-marker"}});
    rejected_request(faulty, RequestError::role);
    auto replay = Json::parse(R"({"messages":[{"role":"user","content":"test"},
        {"role":"assistant","content":[{"type":"redacted_thinking","data":"private-marker"},
        {"type":"tool_use","id":"c","name":"fixture","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"c"}]}]})");
    auto received = counter("messages_received_total");
    require(api.handle(messages + "/count_tokens", replay, stream)["input_tokens"] > 0 &&
                counter("messages_received_total") == received, "Count changed Messages totals");
    auto completed = counter("messages_completed_total");
    auto limited = counter("messages_empty_limit_total");
    replay["max_tokens"] = 1;
    replay["thinking"] = {{"type", "enabled"}};
    backend.reply = tok.encode("thinking only");
    auto short_answer = api.handle(messages, replay, stream);
    require(short_answer["stop_reason"] == "max_tokens" && counter("messages_received_total") == received + 1 &&
                counter("messages_completed_total") == completed + 1 &&
                counter("messages_empty_limit_total") == limited + 1 && searches == 6,
            "Reasoning-only limit accounting");
    auto prefix = plain;
    prefix["messages"].push_back({{"role", "assistant"}, {"content", "The answer is "}});
    prefix["thinking"] = {{"type", "enabled"}};
    prefix["max_tokens"] = 128;
    auto continued = counter("messages_continued_total");
    auto expected_prefix = Chat(tok, "high").render(plain.at("messages"));
    expected_prefix.push_back(think_close);
    auto suffix = tok.encode("The answer is ");
    expected_prefix.insert(expected_prefix.end(), suffix.begin(), suffix.end());
    require(api.handle(messages + "/count_tokens", prefix, stream)["input_tokens"] ==
                expected_prefix.size() && counter("messages_continued_total") == continued,
            "Count-only assistant prefill");
    for (bool streaming : {true, false}) {
        prefix["stream"] = streaming;
        backend.reply = tok.encode("blue");
        auto response = api.handle(messages, prefix, stream);
        require(backend.prompt == expected_prefix && response["content"].size() == 1 &&
                    response["content"][0]["text"] == "blue" && response["stop_reason"] == "end_turn",
                "Assistant prefill lost whitespace, echoed the prefix or reopened thinking");
        if (streaming)
            require(stream.events.at(1)["content_block"]["type"] == "text" &&
                        stream.events.at(2)["delta"]["text"] == "blue",
                    "Assistant continuation streamed in wrong channel");
    }
    try {
        api.handle(chat, prefix, stream);
        require(false, "Chat accepted a Messages prefill");
    } catch (const RequestError &e) {
        require(e.kind == RequestError::last_role, "Unexpected Chat history error");
    }
    auto &last = prefix["messages"].back()["content"];
    for (bool empty : {true, false}) {
        last = Json::array();
        auto expected = Chat(tok, "high").render(plain.at("messages"));
        if (!empty) {
            last.push_back({{"type", "thinking"}, {"thinking", "still "}});
            auto thought = tok.encode("still ");
            expected.insert(expected.end(), thought.begin(), thought.end());
        }
        backend.reply = tok.encode("working</think>ready", true);
        auto response = api.handle(messages, prefix, stream);
        require(backend.prompt == expected && response["content"][0]["thinking"] == "working" &&
                    response["content"][1]["text"] == "ready", "Thinking continuation");
    }
    require(counter("messages_continued_total") == continued + 4, "Continuation accounting");
    // A user block with an empty part list still ends a previous assistant turn.
    auto empty_user = prefix;
    empty_user["messages"].push_back({{"role", "user"}, {"content", Json::array()}});
    api.handle(messages, empty_user, stream);
    require(counter("messages_continued_total") == continued + 4, "Empty user turn was discarded");
    last = Json::array({{{"type", "text"}, {"text", "Looking up example."}}});
    prefix["tool_choice"] = {{"type", "tool"}, {"name", "web_search"}};
    prefix["stream"] = true;
    backend.reply = lookup;
    backend.reply.front() = tok.encode("hello").front();
    api.search = [&](const std::string &q) {
        require(q == "example", "Wrong continued search query");
        ++searches;
        backend.reply = tok.encode("</think>found", true);
        return Json::array();
    };
    auto from_prefix = api.handle(messages, prefix, stream, offered);
    require(searches == 7 && from_prefix["content"][0]["type"] == "server_tool_use" &&
                from_prefix["content"][2]["text"] == "found" &&
                counter("messages_continued_total") == continued + 5,
            "Search result pass inherited the forced choice or prefilled answer");
    // Messages can end in system reminders after a user or tool result.
    auto reminder = Json::parse(R"({"role":"system","content":[{"type":"text","text":"Be brief."}]})");
    auto late = plain;
    late["system"] = "First instruction.";
    late["messages"].push_back(reminder);
    late["stream"] = true;
    auto after_system = counter("messages_after_system_total");
    auto size = api.handle(messages + "/count_tokens", late, stream).at("input_tokens");
    backend.reply = tok.encode("ok");
    auto late_answer = api.handle(messages, late, stream);
    std::string rendered;
    for (int id : backend.prompt)
        rendered += tok.decode(id);
    require(size == backend.prompt.size() && late_answer["content"][0]["text"] == "ok" &&
                rendered.ends_with("<|im_start|>system\nFirst instruction.<|im_end|>\n"
                                   "<|im_start|>user\ntest<|im_end|>\n"
                                   "<|im_start|>system\nBe brief.<|im_end|>\n"
                                   "<|im_start|>assistant\n<think></think>"),
            "Trailing system text moved or changed roles");
    auto invalid_position = plain;
    invalid_position["messages"].push_back({{"role", "assistant"}, {"content", "previous answer"}});
    invalid_position["messages"].push_back(reminder);
    rejected_request(invalid_position, RequestError::system_position);
    try {
        api.handle(chat, late, stream);
        require(false, "Unexpected Chat acceptance of trailing reminder");
    } catch (const RequestError &e) {
        require(e.kind == RequestError::last_role, "Changed Chat history validation");
    }
    auto tool_turn = replay;
    tool_turn["max_tokens"] = 128;
    tool_turn["messages"].push_back(reminder);
    tool_turn["messages"].push_back({{"role", "system"}, {"content", "Use the available search."}});
    tool_turn["tool_choice"] = prefix["tool_choice"];
    backend.reply = lookup;
    backend.reply.insert(backend.reply.begin(), think_close);
    auto searched_late = api.handle(messages, tool_turn, stream, offered);
    require(searches == 8 && searched_late["content"][0]["type"] == "server_tool_use" &&
                searched_late["content"][2]["text"] == "found" &&
                counter("messages_after_system_total") == after_system + 2 &&
                counter("messages_continued_total") == continued + 5,
            "Post-result reminder or search answer turn was misclassified");
    auto expired = replay;
    reminder["clear_at"] = "next_user_message";
    auto &turns = expired["messages"];
    turns.insert(turns.begin() + 1, reminder);
    auto count_history = [&](Json body) {
        return api.handle(messages + "/count_tokens", body, stream).at("input_tokens");
    };
    require(count_history(expired) == count_history(replay), "Tool result did not expire reminder");
    turns[1]["clear_at"] = "never";
    require(count_history(expired) > count_history(replay), "Persistent reminder was discarded");
    for (auto url : {"http://127.0.0.1/", "data:image/png;base64,tw==test", "file:///image.png"}) {
        bool bad = false;
        try {
            image_data(url, settings);
        } catch (...) {
            bad = true;
        }
        require(bad, "Accepted unexpected image source");
    }
    // Exercise the entire request -> scheduler -> output path. Checking only
    // request_sampling would miss an inverted flag passed by the caller.
    // With a 1.25 logit gap nucleus filtering removes B only in direct
    // mode. Its presence penalty can then reverse the ranking on step two.
    {
        auto a = tok.encode("A"), b = tok.encode("B");
        require(a.size() == 1 && b.size() == 1, "Expected single-letter tokens");
        backend.fixed_logits = {{a[0], 1.25f}, {b[0], 0.f}};
        settings.effort = "xhigh";
        auto probe = [&](Json options, bool thinking, double temp, double top, double penalty) {
            auto request = Json::parse(
                R"({"model":"alias","messages":[{"role":"user","content":"Choose letters."}],"max_tokens":32,"seed":42})");
            request["tools"] = Json::array({fn});
            request.update(options);
            for (bool direct_draws : {false, true}) {
                if (direct_draws)
                    request["speculative_rejection"] = false;
                auto response = api.handle(chat, request, stream);
                const auto &msg = response.at("choices").at(0).at("message");
                std::mt19937_64 random(42);
                std::string expected;
                // Draft and target receive identical scores. The first token
                // and the first four proposals use consecutive draws in both
                // modes. Later acceptance checks consume additional RNG draws.
                for (int i = 0; i < (direct_draws ? 32 : 5); ++i) {
                    double gap = 1.25 - penalty * (expected.find('A') != std::string::npos) +
                                 penalty * (expected.find('B') != std::string::npos);
                    double mass = 1 / (1 + std::exp(-std::abs(gap) / temp));
                    double u = std::generate_canonical<double, 53>(random);
                    expected += ((mass >= top || u < mass) == (gap > 0)) ? 'A' : 'B';
                }
                const auto &text = msg.at(thinking ? "reasoning_content" : "content").get_ref<const std::string &>();
                require(backend.prompt.back() == (thinking ? think_open : think_close) &&
                            text.size() == 32 && text.starts_with(expected),
                        "Chat prompt and sampled tokens disagree with requested mode");
            }
        };
        probe(Json::object(), true, 1, .95, 0);
        for (auto mode : {"low", "high", "xhigh"})
            probe({{"reasoning_effort", mode}}, true, 1, .95, 0);
        probe({{"reasoning_effort", "off"}}, false, .7, .8, 1.5);
        probe({{"chat_template_kwargs", {{"enable_thinking", false}}}}, false, .7, .8, 1.5);
        probe({{"temperature", .85}, {"top_p", .99}, {"presence_penalty", .5}}, true, .85, .99, .5);
        probe({{"reasoning_effort", "off"}, {"presence_penalty", 0}}, false, .7, .8, 0);
    }
    std::cout << "Reasoning, UTF-8, stop, parallel calls, typed deltas, image policy and mocked search "
                 "passed\n";
}
