#include "output.hpp"
#include <algorithm>
#include <charconv>
#include <set>
#include <string_view>
namespace cordite {
namespace {
using enum Protocol;
using Str = std::string;
using Ids = std::vector<int>;
using List = std::vector<Str>;
Json array() {
    return Json::array();
}
Json model_card(const Str &id, int context, bool vision) {
    Json inputs = Json::array({"text"});
    if (vision)
        inputs.push_back("image");
    return {{"id", id},
            {"object", "model"},
            {"created", 0},
            {"owned_by", "local"},
            // Common OpenAI-compatible extensions for the served context window.
            {"context_length", context},
            {"max_model_len", context},
            {"meta", {{"n_ctx", context}}},
            {"supports_vision", vision},
            {"capabilities", {{"vision", vision}, {"tools", true}, {"reasoning", true}, {"streaming", true}}},
            {"architecture", {{"modality", vision ? "text+image->text" : "text->text"},
                              {"input_modalities", inputs},
                              {"output_modalities", Json::array({"text"})}}}};
}
// Model IDs can contain slashes. SDKs may percent-encode the whole ID.
Str model_path_id(std::string_view path) {
    Str id;
    for (size_t i = 0; i < path.size(); ++i) {
        if (path[i] != '%') {
            id += path[i];
            continue;
        }
        if (path.size() - i < 3)
            return {};
        auto first = path.data() + i + 1;
        unsigned byte;
        auto [end, ec] = std::from_chars(first, first + 2, byte, 16);
        if (ec != std::errc{} || end != first + 2)
            return {};
        id += char(byte);
        i += 2;
    }
    return id;
}
Str flatten(const Json &v) {
    if (v.is_string())
        return v.get<Str>();
    if (!v.is_array())
        return v.dump();
    Str text;
    for (auto &p : v) {
        if (!text.empty())
            text += '\n';
        text += p.is_object() && p.contains("text") ? p.at("text").get<Str>() : p.dump();
    }
    return text;
}
Json function(Str name, Str description, Json params) {
    return {{"type", "function"},
            {"function", {{"name", name}, {"description", description}, {"parameters", params}}}};
}
struct Request {
    OutputOptions output;
    Json history = array(), tools = array();
    nlohmann::ordered_json rendered_tools = nlohmann::ordered_json::array();
    // Validation policy belongs to each definition, independent of its name.
    ToolValidators validators;
    // Only an explicit strict client function opts into decoding constraints.
    std::set<Str> guided_tools;
    std::vector<Image> images;
    bool search = false, force_search = false;
    void definitions(const Json &b, const Settings &cfg, Protocol mode,
                     nlohmann::ordered_json supplied) {
        // Only the protocol's explicit built-in tool type can opt in.
        // A function name, model alias or Chat search option never can.
        if (b.contains("web_search_options"))
            throw ToolError(ToolError::search);
        bool raw = mode == native || mode == completion;
        if (supplied.is_null() && b.contains("tools"))
            supplied = b.at("tools");
        auto choice = b.value("tool_choice", Json("auto"));
        if (mode == chat || mode == responses)
            output.parallel = b.value("parallel_tool_calls", true);
        if (mode == messages && choice.is_object())
            output.parallel = !choice.value("disable_parallel_tool_use", false);
        if (mode == responses) {
            if (!supplied.is_null())
                output.tools = Json(supplied);
            if (choice == "none" || (choice.is_object() && choice.value("type", "") == "none"))
                output.choice = "none";
            if (b.contains("include")) {
                const auto &include = b.at("include");
                require(include.is_array(), "Expected include array");
                output.include_sources = std::find(include.begin(), include.end(),
                                                   "web_search_call.action.sources") != include.end();
            }
        }
        if (supplied.is_null())
            return;
        require(supplied.is_array(), "Invalid tools");
        if (choice == "none" || (choice.is_object() && choice.value("type", "") == "none"))
            return;
        if (choice != "auto" && !(choice.is_object() && choice.value("type", "") == "auto")) {
            // A forced choice never grants permission to run a client function.
            // Validate the actual built-in declaration and settings below as usual.
            if (mode != messages || supplied.size() != 1 || !choice.is_object() ||
                supplied[0].value("type", "") != "web_search_20250305" ||
                !((choice.value("type", "") == "any" && !choice.contains("name")) ||
                  (choice.value("type", "") == "tool" && choice.value("name", "") == "web_search")))
                throw ToolError(ToolError::choice);
            force_search = true;
        }
        std::set<Str> names;
        for (auto &original : supplied) {
            Json t = original;
            auto kind = t.value("type", "function");
            bool strict = false;
            if (kind == "web_search" || kind.starts_with("web_search_")) {
                if (mode == messages) {
                    for (auto key : {"allowed_domains", "blocked_domains", "user_location", "max_uses"})
                        if (t.contains(key) && t.at(key).is_null())
                            t.erase(key);
                    // Claude Code can serialize both unset filters as [].
                    for (auto key : {"allowed_domains", "blocked_domains"})
                        if (t.contains(key) && t.at(key) == array())
                            t.erase(key);
                }
                auto positive = [](const Json &obj, const char *key) {
                    return !obj.contains(key) ||
                           (obj.at(key).is_number_integer() && obj.at(key) > 0);
                };
                bool supported = (mode == responses &&
                                  (kind == "web_search" || kind == "web_search_preview")) ||
                                 (mode == messages && kind == "web_search_20250305");
                if (!cfg.search || !supported || t.contains("function") ||
                    t.value("name", "web_search") != "web_search" ||
                    !t.value("external_web_access", true) || t.contains("filters") ||
                    t.contains("allowed_domains") || t.contains("blocked_domains") ||
                    t.contains("user_location") || !positive(t, "max_uses") ||
                    !positive(b, "max_tool_calls"))
                    throw ToolError(ToolError::search);
                search = true;
                t = function("web_search", "Search the web for current information.",
                             {{"type", "object"},
                              {"required", {"query"}},
                              {"properties", {{"query", {{"type", "string"}}}}}});
                // Only the query is used for a server dispatch. Keep the
                // built-in prompt and argument checks separate from client strictness.
                validators.emplace("web_search", [](const Json &args) {
                    if (!args.contains("query"))
                        throw ToolError(ToolError::missing);
                    if (!args.at("query").is_string())
                        throw ToolError(ToolError::type);
                    const auto &query = args.at("query").get_ref<const Str &>();
                    if (query.find_first_not_of(" \r\n\t") == Str::npos || query.size() > 1024)
                        throw ToolError(ToolError::type);
                });
            } else {
                if (raw)
                    continue;
                if (kind != "function" && kind != "custom")
                    throw RequestError(RequestError::tool_kind);
                // Chat nests strict in function. Responses and Messages use flat tools.
                bool nested = t.contains("function");
                auto &definition = nested ? t.at("function") : t;
                auto flag = definition.value("strict", Json(nullptr));
                if ((nested && t.contains("strict")) || (!nested && mode == chat && !flag.is_null()) ||
                    (!flag.is_null() && !flag.is_boolean()))
                    throw ToolError(ToolError::schema);
                if (!t.contains("function"))
                    t = function(t.at("name"), t.value("description", ""),
                                 t.value("input_schema", t.value("parameters", Json::object())));
                strict = flag == true;
            }
            auto name = t.at("function").at("name").get<Str>();
            if (!valid_tool_name(name) || !names.insert(name).second)
                throw RequestError(RequestError::tool_name);
            if (strict) {
                const auto &fn = t.at("function");
                if (!fn.contains("parameters"))
                    throw ToolError(ToolError::schema);
                validators.emplace(name, compile_tool_schema(fn.at("parameters"), mode == messages));
                guided_tools.insert(name);
            }
            if (original.contains("function") && Json(original) == t)
                rendered_tools.push_back(std::move(original));
            else {
                nlohmann::ordered_json schema = t.at("function").at("parameters");
                for (auto key : {"parameters", "input_schema"})
                    if (original.contains(key) && Json(original.at(key)) == t["function"]["parameters"])
                        schema = original.at(key);
                rendered_tools.push_back({{"type", "function"},
                                          {"function", {{"name", name},
                                                        {"description", t["function"].value("description", "")},
                                                        {"parameters", std::move(schema)}}}});
            }
            tools.push_back(std::move(t));
        }
    }
    void force_lookup(Job &j, const Tokenizer &tok, bool thinking) const {
        // Preserve the reasoning phase. Force only the first answer control,
        // then use the existing tag grammar and let the model supply the query.
        constrain_tools(j, tok, tools, {"web_search"}, thinking);
        if (!thinking)
            j.tool_tokens = {call_start};
        j.tool_step = [step = std::move(j.tool_step), thinking](int id) mutable {
            auto allowed = step(id);
            if (thinking && id == think_close) {
                thinking = false;
                return Ids{call_start};
            }
            return allowed;
        };
        j.advance = [channel = ChatOutput(thinking)](int id) mutable {
            return channel.push(id) == ChatOutput::Channel::answer && id == call_end;
        };
    }
    void message(Str role, Json value) {
        history.push_back({{"role", role}, {"content", std::move(value)}});
    }
    void parse(const Json &input, Api &api, Protocol mode) {
        if (input.is_string()) {
            message("user", input);
            return;
        }
        require(input.is_array(), "Expected messages");
        size_t last_user = 0;
        if (mode == messages)
            for (size_t i = 0; i < input.size(); ++i)
                if (input[i].value("role", "") == "user")
                    last_user = i;
        for (size_t index = 0; index < input.size(); ++index) {
            const auto &m = input[index];
            auto type = m.value("type", "message");
            if (type == "function_call_output") {
                history.push_back({{"role", "tool"},
                                   {"tool_call_id", m.at("call_id")},
                                   {"content", flatten(m.at("output"))}});
                continue;
            }
            if (type == "function_call") {
                Json call = {{"type", "function"},
                             {"id", m.at("call_id")},
                             {"function", {{"name", m.at("name")}, {"arguments", m.at("arguments")}}}};
                if (history.empty() || history.back()["role"] != "assistant")
                    message("assistant", "");
                history.back()["tool_calls"].push_back(call);
                continue;
            }
            if (type == "reasoning")
                continue;
            if (mode == responses && type == "web_search_call") {
                // Replayed provider events are historical. Never rerun a
                // query or promote client-supplied URLs to trusted results.
                require(m.value("status", "") == "completed" && !m.value("id", "").empty() &&
                            m.at("action").value("type", "") == "search",
                        "Unsupported search history");
                continue;
            }
            auto role = m.at("role").get<Str>();
            auto content = m.value("content", Json(nullptr));
            if (mode == messages && (role == "system" || role == "developer")) {
                // Keep late instructions in position. A user turn containing
                // only tool results also expires a turn-scoped reminder.
                auto clear = m.value("clear_at", "never");
                require(clear == "never" || clear == "next_user_message", "Invalid clear_at");
                if (clear == "next_user_message" && index < last_user)
                    continue;
                role = "system";
                require(content.is_string() || content.is_array(), "Invalid system message");
                if (content.is_array())
                    for (const auto &part : content)
                        require(part.at("type") == "text", "Expected system text");
            }
            if (role == "assistant") {
                Json a = {{"role", role}, {"content", ""}};
                if (m.contains("reasoning_content"))
                    a["reasoning_content"] = m.at("reasoning_content");
                else if (m.contains("reasoning") && (m.at("reasoning").is_string() || m.at("reasoning").is_array()))
                    a["reasoning_content"] = m.at("reasoning");
                if (m.contains("tool_calls"))
                    a["tool_calls"] = m.at("tool_calls");
                if (content.is_array()) {
                    Str text, thought;
                    for (size_t i = 0; i < content.size(); ++i) {
                        const auto &p = content[i];
                        auto t = p.at("type");
                        if (mode == messages && t == "server_tool_use") {
                            // Replayed server blocks are history only. A prior
                            // result must never be treated as a new lookup.
                            if (p.value("name", "") != "web_search" || p.value("id", "").empty() ||
                                !p.contains("input") || !p.at("input").is_object() || i + 1 == content.size() ||
                                a.contains("tool_calls"))
                                throw ToolError(ToolError::history);
                            const auto &result = content[++i];
                            if (result.value("type", "") != "web_search_tool_result" ||
                                result.value("tool_use_id", "") != p.value("id", "") ||
                                !result.contains("content"))
                                throw ToolError(ToolError::history);
                            a["content"] = std::move(text);
                            if (!thought.empty())
                                a["reasoning_content"] = std::move(thought);
                            a["tool_calls"].push_back(
                                {{"type", "function"}, {"id", p.at("id")},
                                 {"function", {{"name", "web_search"}, {"arguments", p.at("input")}}}});
                            history.push_back(std::move(a));
                            history.push_back({{"role", "tool"}, {"tool_call_id", p.at("id")},
                                               {"content", result.at("content").dump()}});
                            a = {{"role", role}, {"content", ""}};
                            text.clear();
                            thought.clear();
                        } else if (t == "tool_use")
                            a["tool_calls"].push_back(
                                {{"type", "function"},
                                 {"id", p.at("id")},
                                 {"function", {{"name", p.at("name")}, {"arguments", p.at("input")}}}});
                        else if (t == "thinking")
                            thought += p.at("thinking").get<Str>();
                        else if (mode == messages && t == "redacted_thinking")
                            continue; // Opaque provider data has no local reasoning text.
                        else if (t == "text" || t == "output_text")
                            text += p.at("text").get<Str>();
                        else
                            throw RequestError(RequestError::assistant_block);
                    }
                    if (!content.empty() && content.back().at("type") == "web_search_tool_result")
                        continue;
                    a["content"] = text;
                    if (!thought.empty())
                        a["reasoning_content"] = thought;
                } else
                    a["content"] = content;
                history.push_back(a);
                continue;
            }
            if (role == "tool") {
                history.push_back({{"role", role},
                                   {"tool_call_id", m.at("tool_call_id")},
                                   {"content", flatten(content)}});
                continue;
            }
            if (!content.is_array()) {
                message(role, content);
                continue;
            }
            Json parts = array();
            for (auto &p : content) {
                auto t = p.at("type");
                if (t == "text" || t == "input_text")
                    parts.push_back({{"type", "text"}, {"text", p.at("text")}});
                else if (t == "tool_result") {
                    history.push_back({{"role", "tool"},
                                       {"tool_call_id", p.at("tool_use_id")},
                                       {"content", mode == messages && !p.contains("content")
                                                       ? "" : flatten(p.at("content"))}});
                } else if (t == "image" || t == "image_url" || t == "input_image") try {
                    require(api.vision && role == "user" && images.size() < 4, "Images unavailable");
                    Str url;
                    if (t == "image") {
                        auto &src = p.at("source");
                        if (src.at("type") == "base64")
                            url = "data:" + src.at("media_type").get<Str>() + ";base64," +
                                  src.at("data").get<Str>();
                        else
                            url = src.at("url").get<Str>();
                    } else {
                        auto &u = p.at("image_url");
                        url = (u.is_string() ? u : u.at("url")).get<Str>();
                    }
                    images.push_back(api.vision->encode(image_data(url, api.cfg)));
                    parts.push_back({{"type", "image"}});
                } catch (const std::exception &) {
                    throw RequestError(RequestError::image);
                } else
                    throw RequestError(RequestError::user_block);
            }
            if (!parts.empty() || (mode == messages && role == "user" && content.empty()))
                message(role, parts);
        }
    }
    Chat::Tail tail(Protocol mode, bool thinking) const {
        if (history.empty())
            throw RequestError(mode == messages ? RequestError::no_turn : RequestError::last_role);
        const auto &last = history.back();
        if (last.at("role") == "user" || last.at("role") == "tool")
            return Chat::Tail::fresh;
        if (mode != messages)
            throw RequestError(RequestError::last_role);
        if (last.at("role") == "system") {
            // Consecutive reminders form a group. Keep top-level system
            // instructions distinct from an actual user or tool turn.
            size_t i = history.size();
            while (i && history[i - 1].at("role") == "system")
                --i;
            if (!i)
                throw RequestError(RequestError::no_turn);
            const auto &role = history[i - 1].at("role");
            if (role != "user" && role != "tool")
                throw RequestError(RequestError::system_position);
            return Chat::Tail::after_system;
        }
        if (last.at("role") != "assistant")
            throw RequestError(RequestError::role);
        if (thinking && (last.at("content").is_null() || last.at("content") == "") &&
            (!last.contains("tool_calls") || last.at("tool_calls").empty()))
            return Chat::Tail::continue_thinking;
        return Chat::Tail::continue_answer;
    }
    void render(Job &job, const Tokenizer &tok, Str effort, Chat::Tail tail) {
        Ids counts;
        for (auto &im : images)
            counts.push_back(im.h * im.w);
        job.prompt = Chat(tok, effort).render(history, rendered_tools, counts, tail);
        if (images.empty())
            return;
        auto &media = job.media;
        size_t k = 0;
        int pos = 0;
        for (size_t i = 0; i < job.prompt.size();) {
            if (job.prompt[i] != 248056) {
                media.positions.push_back({pos, pos, pos});
                i++;
                pos++;
                continue;
            }
            auto &im = images.at(k++);
            media.owners.push_back(im.embeddings);
            auto data = static_cast<const uint16_t *>(im.embeddings.get());
            for (int h = 0; h < im.h; h++)
                for (int w = 0; w < im.w; w++) {
                    require(job.prompt.at(i) == 248056, "Image length mismatch");
                    media.positions.push_back({pos, pos + h, pos + w});
                    media.patches[i++] = data;
                    data += 2048;
                }
            pos += std::max(im.h, im.w);
        }
        require(k == images.size(), "Missing image");
        media.delta = pos - int(job.prompt.size());
    }
};
void configure(Job &j, Json b, bool direct, bool raw, const Tokenizer &tok, DraftVocab vocab_mode) {
    auto &s = j.sampling;
    for (auto it = b.begin(); it != b.end();)
        if (it->is_null())
            it = b.erase(it);
        else
            ++it;
    j.unbounded = true;
    for (auto key : {"max_new_tokens", "max_output_tokens", "max_completion_tokens", "max_tokens"}) {
        if (!b.contains(key))
            continue;
        const auto &value = b.at(key);
        if (!value.is_number_integer() || value <= 0 || value > long_limit)
            throw RequestError(RequestError::output_limit);
        j.count = value.get<int>();
        j.unbounded = false;
        break;
    }
    try {
        s = request_sampling(b, !direct);
        s.draft_vocab = b.contains("draft_vocab") ? parse_draft_vocab(b.at("draft_vocab").get<Str>())
                                                  : vocab_mode;
        s.history_copy = b.value("history_copy", false);
        s.lookup = b.value("prompt_lookup", false);
        require(vocab_mode != DraftVocab::full || s.draft_vocab == DraftVocab::full,
                "Reduced draft graphs are disabled");
        require(!s.history_copy || !s.lookup, "Conflicting copy policies");
    } catch (const std::exception &) {
        throw RequestError(RequestError::sampling);
    }
    s.seed = b.value("seed", uint64_t(std::random_device{}()));
    s.depth = 0;
    s.staged = true;
    s.rejection = b.value("speculative_rejection", true);
    j.ignore_eos = raw && b.value("ignore_eos", false);
    j.stops = b.value("stop_token_ids", Ids{});
    if (b.value("n", 1) != 1 || b.contains("logit_bias") || b.contains("logprobs"))
        throw RequestError(RequestError::sampling);
    auto fmt = b.value("response_format", Json::object());
    if (b.contains("text") && b.at("text").is_object())
        fmt = b.at("text").value("format", fmt);
    if (b.contains("json_schema")) {
        auto schema = b.at("json_schema");
        if (schema.is_string())
            schema = Json::parse(schema.get<Str>());
        constrain_json(j, tok, schema);
    } else if (fmt.value("type", "text") == "json_object")
        constrain_json(j, tok, {{"type", "object"}});
    else if (fmt.value("type", "text") == "json_schema")
        constrain_json(j, tok,
                       fmt.contains("schema") ? fmt.at("schema") : fmt.at("json_schema").at("schema"));
    else
        require(fmt.value("type", "text") == "text", "Unsupported output format");
}
struct Subscription {
    std::shared_ptr<Job> job;
    Api &api;
    Str id;
    Subscription(std::shared_ptr<Job> job, Api &api, Str id) : job(job), api(api), id(id) {
        std::lock_guard lock(api.guard);
        require(api.active.emplace(id, job).second, "Duplicate request");
    }
    ~Subscription() {
        job->cancel = true;
        std::lock_guard lock(api.guard);
        api.active.erase(id);
    }
};
// Hold a potentially split UTF-8 character and any suffix that could still be a stop.
struct Pending {
    Output &out;
    List stops;
    Str text, matched;
    bool reasoning = false;
    void flush(bool final) {
        size_t n = text.size();
        if (!reasoning)
            for (auto &s : stops) {
                size_t at = text.find(s);
                if (at != Str::npos) {
                    if (at < n) {
                        n = at;
                        matched = s;
                    }
                    continue;
                }
                if (final)
                    continue;
                for (size_t i = 1; i < s.size() && i <= text.size(); i++)
                    if (text.ends_with(std::string_view(s).substr(0, i)))
                        n = std::min(n, text.size() - i);
            }
        if (!final && n) {
            size_t i = n - 1;
            while (i && (text[i] & 192) == 128)
                i--;
            unsigned char c = text[i];
            if (i + (c >= 240 ? 4 : c >= 224 ? 3 : c >= 192 ? 2 : 1) > n)
                n = i;
        }
        if (n)
            out.text(reasoning, text.substr(0, n));
        text.erase(0, n);
    }
    void push(bool thought, Str part) {
        if (reasoning != thought)
            flush(true);
        reasoning = thought;
        text += part;
        flush(false);
    }
};
Str request_id(Protocol p) {
    static std::atomic<uint64_t> next{0};
    return Str(p == messages    ? "msg_"
               : p == responses ? "resp_"
               : p == chat      ? "chatcmpl-"
                                : "cmpl-") +
           std::to_string(std::time(nullptr)) + "_" + std::to_string(++next);
}
} // namespace
// Resolve once so prompt rendering, sampling and output parsing agree.
std::string request_effort(const Json &body, std::string fallback) {
    auto effort = std::move(fallback);
    auto present = [](const Json &obj, const char *key) {
        return obj.contains(key) && !obj.at(key).is_null();
    };
    auto set_effort = [&](const Json &obj, const char *key) {
        if (present(obj, key))
            effort = obj.at(key).get<std::string>();
    };
    auto enable = [&](const Json &obj) {
        if (present(obj, "enable_thinking")) {
            if (!obj.at("enable_thinking").get<bool>())
                effort = "off";
            else if (effort == "off" || effort == "none")
                effort = "high";
        }
    };
    if (present(body, "sampling_params")) {
        const auto &p = body.at("sampling_params");
        set_effort(p, "reasoning_effort");
        enable(p);
    }
    set_effort(body, "reasoning_effort");
    if (present(body, "reasoning"))
        set_effort(body.at("reasoning"), "effort");
    if (present(body, "thinking"))
        effort = body.at("thinking").at("type") == "disabled" ? "off" : "high";
    enable(body);
    if (present(body, "chat_template_kwargs")) {
        const auto &kwargs = body.at("chat_template_kwargs");
        set_effort(kwargs, "reasoning_effort");
        enable(kwargs);
    }
    if (effort == "none")
        effort = "off";
    if (effort == "medium")
        effort = "high";
    require(effort == "off" || effort == "low" || effort == "high" || effort == "xhigh",
            "Invalid reasoning effort");
    return effort;
}

Sampling request_sampling(const Json &params, bool thinking) {
    auto s = Sampling::qwen(thinking);
    auto read = [&](const char *key, auto &field) {
        auto it = params.find(key);
        if (it != params.end() && !it->is_null())
            it->get_to(field);
    };
    read("temperature", s.temperature);
    read("top_k", s.top_k);
    read("top_p", s.top_p);
    read("min_p", s.min_p);
    read("presence_penalty", s.presence);
    read("frequency_penalty", s.frequency);
    read("repetition_penalty", s.repetition);
    if (s.top_k == 0 || s.top_k == -1)
        s.top_k = vocab;
    require(s.temperature >= 0 && s.temperature <= 100 && s.top_p > 0 && s.top_p <= 1 &&
                s.top_k > 0 && s.top_k <= vocab && std::abs(s.presence) <= 2 &&
                std::abs(s.frequency) <= 2 && s.repetition > 0 && s.repetition <= 100 &&
                s.min_p >= 0 && s.min_p <= 1,
            "Unsupported sampling request");
    return s;
}
Json Api::handle(const Str &route, Json b, Sink &sink, nlohmann::ordered_json original_tools) {
    const bool is_messages = route == "POST /v1/messages";
    if (is_messages)
        ++messages_received;
    RequestError::Kind stage = RequestError::options;
    try {
        auto result = process(route, std::move(b), sink, std::move(original_tools), stage);
        if (is_messages && result.contains("stop_reason"))
            ++messages_completed;
        return result;
    } catch (const ToolError &error) {
        tool_errors[error.kind]++;
        throw;
    } catch (const RequestError &error) {
        request_errors[error.kind]++;
        throw;
    } catch (const std::exception &) {
        request_errors[stage]++;
        throw RequestError(stage);
    }
}
Json Api::process(const Str &route, Json b, Sink &sink, nlohmann::ordered_json original_tools,
                  RequestError::Kind &stage) {
    const Str prefix = "POST /v1/responses/";
    if (route == "POST /abort_request" || (route.starts_with(prefix) && route.ends_with("/cancel"))) {
        auto id = route == "POST /abort_request"
                      ? b.at("rid").get<Str>()
                      : route.substr(prefix.size(), route.size() - prefix.size() - 7);
        std::lock_guard lock(guard);
        auto it = active.find(id);
        if (it == active.end())
            return nullptr;
        auto job = it->second.lock();
        if (!job)
            return nullptr;
        job->cancel = true;
        return {{"id", id}, {"status", "cancelled"}};
    }
    auto models = cfg.aliases;
    models.push_back(cfg.model);
    auto &stats = engine.stats;
    int cap = cfg.extended ? long_limit : limit;
    require(stats.healthy, "Scheduler unavailable");
    if (route == "GET /health" || route == "GET /health_generate")
        return {{"status", "ok"}};
    if (route == "GET /server_info" || route == "GET /get_model_info" || route == "GET /model_info")
        return {{"served_model_name", cfg.model},
                {"accept_any_model_name", cfg.accept_any_model_name},
                {"context_length", cap},
                {"kv_storage", stats.long_kv.load() ? "fp8_e5m2" : "bf16"},
                {"max_running_requests", cfg.slots},
                {"supports_vision", vision != nullptr},
                {"draft_vocab", draft_vocab_name(cfg.draft_vocab)},
                {"prefix_cache", cfg.prefix_cache},
                {"active_requests", stats.active.load()},
                {"waiting_requests", stats.waiting.load()},
                {"paused_requests", stats.paused.load()},
                {"max_queued_requests", cfg.slots},
                {"max_batch", stats.largest.load()},
                {"tensor_prefill_rows", stats.tensor_rows.load()},
                {"tensor_prefill_tokens", stats.tensor_tokens.load()},
                {"engram_format", cfg.fp8_engrams ? "fp8" : "bf16"},
                {"engram_host_capacity_rows", cfg.host_rows},
                {"engram_compressed_bytes", cfg.compressed_bytes},
                {"engram_hot_mib", stats.hot_mib.load()},
                {"engram_capacity_mib", stats.hot_capacity.load()},
                {"engram_hot_sharded", stats.hot_sharded.load()},
                {"engram_hot_auto", stats.hot_automatic.load()},
                {"engram_device_rows", stats.device_rows.load()},
                {"engram_hot_extra_mib", {stats.hot_extra[0].load(), stats.hot_extra[1].load()}},
                {"engram_shard_rows", stats.hot_occupied.load()}};
    if (route == "GET /v1/models") {
        Json list = array();
        for (auto &id : models)
            list.push_back(model_card(id, cap, vision != nullptr));
        return {{"object", "list"}, {"data", std::move(list)}, {"first_id", models.front()},
                {"last_id", models.back()}, {"has_more", false}};
    }
    constexpr std::string_view model_prefix = "GET /v1/models/";
    if (route.starts_with(model_prefix)) {
        auto id = model_path_id(std::string_view(route).substr(model_prefix.size()));
        if (id.empty() || std::find(models.begin(), models.end(), id) == models.end())
            return nullptr;
        return model_card(id, cap, vision != nullptr);
    }
    if (route == "GET /metrics") {
        Str result;
        auto metric = [&](const Str &key, uint64_t value) {
            result += "cordite_";
            result += key;
            result += " " + std::to_string(value) + "\n";
        };
        metric("active_requests", stats.active);
        metric("long_kv_active", stats.long_kv);
        metric("waiting_requests", stats.waiting);
        metric("paused_requests", stats.paused);
        metric("requests_total", stats.requests);
        metric("finished_requests_total", stats.finished);
        metric("rejected_total", stats.rejected);
        metric("length_limited_total", stats.limited);
        metric("kv_growths_total", stats.growths);
        metric("kv_moves_total", stats.moves);
        metric("kv_pauses_total", stats.pauses);
        metric("kv_rebuilds_total", stats.rebuilds);
        metric("replayed_tokens_total", stats.replayed);
        metric("cancelled_total", stats.cancelled);
        metric("errors_total", stats.errors);
        metric("messages_received_total", messages_received);
        metric("messages_completed_total", messages_completed);
        metric("messages_empty_limit_total", messages_empty_limit);
        metric("messages_continued_total", messages_continued);
        metric("messages_after_system_total", messages_after_system);
        metric("chat_reasoning_off_total", chat_reasoning_off);
        metric("chat_reasoning_text_total", chat_reasoning_text);
        metric("chat_reasoning_immediate_close_total", chat_reasoning_immediate_close);
        metric("chat_reasoning_blank_total", chat_reasoning_blank);
        for (int i = 0; i < RequestError::count; ++i)
            metric(Str(RequestError::details[i].code) + "_errors_total", request_errors[i]);
        for (int i = 0; i < ToolError::count; ++i)
            metric(Str(ToolError::codes[i]) + "_errors_total", tool_errors[i]);
        metric("prompt_tokens_total", stats.prompt);
        metric("cached_tokens_total", stats.cached);
        metric("prefix_cache_hits_total", stats.cache_hits);
        metric("prefix_cache_misses_total", stats.cache_misses);
        metric("prefix_cache_bypasses_total", stats.cache_bypasses);
        metric("generated_tokens_total", stats.generated);
        metric("prefill_tokens_total", stats.prefilled);
        metric("decode_tokens_total", stats.decoded);
        metric("prefill_tokens_per_second", stats.prefill_tps);
        metric("decode_tokens_per_second", stats.decode_tps);
        metric("prefill_nanoseconds_total", stats.prefill_ns);
        metric("decode_nanoseconds_total", stats.decode_ns);
        metric("first_tokens_total", stats.first_tokens);
        metric("ttft_nanoseconds_total", stats.ttft_ns);
        metric("mtp_rounds_total", stats.rounds);
        metric("mtp_proposed_tokens_total", stats.proposed);
        metric("mtp_accepted_tokens_total", stats.accepted);
        metric("mtp_draft_70k_total", stats.draft_small_calls);
        metric("mtp_draft_103k_total", stats.draft_wide_calls);
        metric("mtp_draft_full_total", stats.draft_full_calls);
        metric("mtp_copy_rounds_total", stats.copy_rounds);
        metric("engram_prefill_reads_total", stats.prefill_reads);
        metric("engram_uring_reads_total", stats.uring_reads);
        metric("engram_staged_tokens_total", stats.staged_tokens);
        metric("engram_reused_rows_total", stats.reused_rows);
        metric("engram_early_rows_total", stats.early_rows);
        metric("engram_host_hits_total", stats.host_hits);
        metric("engram_host_misses_total", stats.host_misses);
        metric("engram_hot_hits_total", stats.hot_hits);
        metric("engram_upload_rows_total", stats.hot_uploads);
        metric("engram_prefetched_chunks_total", stats.ahead);
        return result;
    }
    for (auto it = b.begin(); it != b.end();)
        if (it->is_null())
            it = b.erase(it);
        else
            ++it;
    auto model = b.value("model", cfg.model);
    if (!cfg.accept_any_model_name && std::find(models.begin(), models.end(), model) == models.end())
        throw RequestError(RequestError::model);
    if (route == "POST /detokenize") {
        Str s;
        for (int id : b.at(b.contains("tokens") ? "tokens" : "input_ids").get<Ids>())
            s += tok.decode(id);
        return {{"text", s}, {"prompt", s}};
    }
    bool count = route == "POST /v1/messages/count_tokens" || route == "POST /tokenize";
    if (count && (b.contains("text") || b.contains("prompt")) && !b.contains("messages")) {
        auto ids = tok.encode(b.at(b.contains("text") ? "text" : "prompt").get<Str>(),
                              b.value("add_special_tokens", false));
        return {{"count", ids.size()}, {"tokens", ids}, {"input_ids", ids}};
    }
    Protocol mode;
    if (route == "POST /generate")
        mode = native;
    else if (route == "POST /v1/completions")
        mode = completion;
    else if (route == "POST /v1/chat/completions")
        mode = chat;
    else if (route == "POST /v1/responses")
        mode = responses;
    else if (route == "POST /v1/messages" || count)
        mode = messages;
    else
        return nullptr;
    bool raw = mode == native || mode == completion;
    Json params = Json::object();
    if (mode == native) {
        if (b.contains("sampling_params") && !b["sampling_params"].is_null())
            params = b.at("sampling_params");
        require(params.is_object(), "Expected sampling_params object");
        for (auto key : {"temperature", "top_k", "top_p", "min_p", "presence_penalty",
                         "frequency_penalty", "repetition_penalty", "seed", "max_new_tokens",
                         "max_tokens", "max_output_tokens", "max_completion_tokens"})
            if ((!params.contains(key) || params[key].is_null()) && b.contains(key))
                params[key] = b.at(key);
    } else
        for (auto &[k, v] : b.items()) {
            if (k == "messages" || k == "input" || k == "tools" || k == "prompt" ||
                k == "instructions" || k == "system")
                continue;
            params[k] = v;
        }
    // Raw inputs provide their own prompt and have no template to inspect.
    // Keep the thinking preset unless the caller indicates a different mode.
    stage = RequestError::effort;
    auto effort = request_effort(b, raw ? "high" : cfg.effort);
    stage = RequestError::stops;
    auto stop = params.value("stop", params.value("stop_sequences", Json(nullptr)));
    List stops;
    if (stop.is_string())
        stops.push_back(stop.get<Str>());
    else if (!stop.is_null())
        stops = stop.get<List>();
    require(stops.size() <= 16, "Too many stops");
    for (auto &s : stops)
        require(!s.empty() && s.size() <= 256, "Invalid stop");
    Request req;
    stage = RequestError::tools;
    req.definitions(b, cfg, mode, std::move(original_tools));
    if (!raw) {
        stage = RequestError::history;
        require(!b.contains("previous_response_id"), "Send full history");
        for (auto key : {"instructions", "system"})
            if (b.contains(key))
                req.message("system", flatten(b.at(key)));
        req.parse(b.at(mode == responses ? "input" : "messages"), *this, mode);
    }
    stage = RequestError::options;
    auto id = mode == native ? b.value("rid", request_id(mode)) : request_id(mode);
    require(!id.empty() && id.size() <= 128, "Invalid request ID");
    bool stream = b.value("stream", false);
    if (mode == messages && b.contains("thinking"))
        req.output.omit_thinking = b.at("thinking").value("display", Json(nullptr)) == "omitted";
    if (stream && (mode == chat || mode == completion) && b.contains("stream_options")) {
        const auto &options = b.at("stream_options");
        require(options.is_object(), "Expected stream_options object");
        if (options.contains("include_usage") && !options.at("include_usage").is_null())
            req.output.include_usage = options.at("include_usage").get<bool>();
    }
    Usage prior;
    Str search_query;
    Json search_results;
    for (;;) {
        auto job = std::make_shared<Job>();
        auto &j = *job;
        stage = RequestError::format;
        configure(j, params, effort == "off", raw, tok, cfg.draft_vocab);
        if (!j.unbounded)
            j.count -= prior.generated;
        j.salt = b.value("cache_salt", "");
        j.shared_prefix = cfg.prefix_cache && !b.contains("cache_salt");
        auto tail = Chat::Tail::fresh;
        if (raw) {
            stage = RequestError::render;
            auto &input = b.at(mode == completion        ? "prompt"
                               : b.contains("input_ids") ? "input_ids"
                                                         : "text");
            if (input.is_string())
                j.prompt = tok.encode(input.get<Str>(), mode == native);
            else
                j.prompt = input.get<Ids>();
            input = nullptr; // Release the JSON array while a raw request waits for KV.
            for (int k : j.prompt)
                require(k >= 0 && k < vocab, "Invalid input ID");
        } else {
            require(!j.constrain || (effort == "off" && req.tools.empty()),
                    "JSON requires direct mode without tools");
            stage = RequestError::render;
            tail = req.tail(mode, effort != "off");
            if (mode == messages && b.contains("output_config")) {
                stage = RequestError::format;
                const auto &config = b.at("output_config");
                require(config.is_object(), "Invalid output_config");
                if (config.contains("format") && !config.at("format").is_null()) {
                    const auto &format = config.at("format");
                    require(format.at("type") == "json_schema" && !j.constrain && req.tools.empty() &&
                                tail != Chat::Tail::continue_answer,
                            "Invalid Messages output format or incompatible tools or prefix");
                    constrain_json(j, tok, format.at("schema"), effort != "off");
                }
                stage = RequestError::render;
            }
            req.render(j, tok, effort, tail);
        }
        if (count) {
            if (route == "POST /tokenize")
                return {{"count", j.prompt.size()}, {"tokens", j.prompt}, {"input_ids", j.prompt}};
            return {{"input_tokens", j.prompt.size()}};
        }
        int prompt = j.prompt.size();
        Output out(sink, req.output, mode, stream && !req.search, id, model, prompt);
        Pending pending{out, stops, {}, {}};
        // A prefilled answer is already past the thinking delimiter, even
        // when the request uses the thinking sampler.
        const bool thinking = effort != "off" && tail != Chat::Tail::continue_answer;
        ChatOutput parser(thinking);
        ToolParser calls(req.tools, req.validators);
        stage = RequestError::tools;
        if (req.force_search)
            req.force_lookup(j, tok, thinking);
        else if (!req.guided_tools.empty())
            guide_tools(j, tok, req.tools, req.guided_tools, thinking);
        if (!req.output.parallel && !req.tools.empty() && !req.force_search) {
            // Stop on the committed closing control. No second call can
            // leak into a streamed delta, even within a speculative round.
            j.advance = [channel = ChatOutput(thinking), inside = false](int token) mutable {
                if (channel.push(token) != ChatOutput::Channel::answer)
                    return false;
                if (token == call_start)
                    inside = true;
                return inside && token == call_end;
            };
        }
        // If a best-effort call cannot be represented as one function and
        // a JSON object, keep the original markup as text. Never invent a
        // terminator, discard duplicate keys, or publish a partial tool delta.
        Str markup;
        int literal_depth = 0;
        const bool has_best_effort = req.validators.size() < req.tools.size();
        auto best_effort = [&] { return has_best_effort && !req.validators.contains(calls.name); };
        auto tool_token = [&](int token, const Str &piece) {
            if (has_best_effort)
                markup += piece;
            try {
                calls.push(token, piece);
            } catch (const ToolError &) {
                if (!best_effort())
                    throw;
                calls.active = false;
                literal_depth = token == call_end ? 0 : token == call_start ? 2 : 1;
                pending.push(false, std::move(markup));
                markup.clear();
                return;
            }
            if (!calls.active) {
                markup.clear();
                out.tool(int(calls.calls.size()) - 1, calls.calls.back().at("function"));
            }
        };
        stage = RequestError::options;
        Subscription subscription{job, *this, id};
        require(!sink.disconnected(), "Disconnected");
        stage = RequestError::context;
        if (!engine.submit(job))
            throw QueueFull{};
        if (tail == Chat::Tail::after_system)
            ++messages_after_system;
        else if (tail != Chat::Tail::fresh)
            ++messages_continued;
        stage = RequestError::generation;
        out.start();
        bool immediate_close = false;
        if (!search_query.empty())
            out.web_search(search_query, search_results);
        for (;;) {
            int token = j.read();
            if (token == -1)
                break;
            if (sink.disconnected())
                throw std::runtime_error("Disconnected");
            if (token < 0 || !pending.matched.empty())
                continue;
            if (!out.generated)
                immediate_close = token == think_close;
            out.generated++;
            out.cached = j.cached;
            if (mode == native)
                out.ids.push_back(token);
            auto channel = raw ? ChatOutput::Channel::answer : parser.push(token);
            if (channel == ChatOutput::Channel::ignored)
                continue;
            if (channel == ChatOutput::Channel::reasoning)
                ++out.reasoning_tokens;
            auto piece = tok.decode(token);
            if (literal_depth && channel == ChatOutput::Channel::answer) {
                literal_depth += (token == call_start) - (token == call_end);
            } else if (!raw && !req.tools.empty() && channel == ChatOutput::Channel::answer &&
                       (token == call_start || calls.active)) {
                pending.flush(true);
                tool_token(token, piece);
                if (!pending.matched.empty())
                    j.cancel = true;
                continue;
            }
            pending.push(channel == ChatOutput::Channel::reasoning, piece);
            if (!pending.matched.empty())
                j.cancel = true;
        }
        require(!j.failed, "Generation failed");
        if (j.cancel && pending.matched.empty()) {
            Json cancelled = {{"id", id}, {"status", "cancelled"}};
            out.event(mode == responses ? "response.cancelled" : "cancelled", cancelled);
            return cancelled;
        }
        // A client may list the closing control as a stop token. The
        // scheduler consumes it, but it still terminates the active call.
        // Never infer a terminator from EOS, cancellation or a length cap.
        if (calls.active && j.stop_token == call_end)
            tool_token(call_end, tok.decode(call_end));
        if (calls.active) {
            if (!best_effort())
                throw ToolError(j.reason == "length" ? ToolError::truncated : ToolError::incomplete);
            pending.push(false, std::move(markup));
        }
        if (pending.matched.empty())
            pending.flush(true);
        if (j.constrain)
            require(Json::accept(out.answer) && j.reason == "stop", "Incomplete JSON");
        int index = 0;
        for (auto &call : calls.calls)
            call["id"] = out.call_id(index++);
        if (mode == messages && j.reason == "length" && out.answer.empty() &&
            calls.calls.empty() && search_query.empty() && pending.matched.empty())
            ++messages_empty_limit;
        if (req.search) {
            bool builtin = false;
            for (auto &c : calls.calls)
                builtin |= c["function"]["name"] == "web_search";
            if (req.force_search && !builtin)
                throw ToolError(j.reason == "length" ? ToolError::truncated : ToolError::incomplete);
            if (builtin) {
                if (calls.calls.size() != 1)
                    throw ToolError(ToolError::search);
                if (j.generated >= j.count)
                    throw ToolError(ToolError::truncated);
                auto args = Json::parse(calls.calls[0]["function"]["arguments"].get<Str>());
                search_query = args.at("query").get<Str>();
                if (sink.disconnected())
                    throw std::runtime_error("Disconnected");
                stage = RequestError::search;
                try {
                    search_results = search(search_query);
                } catch (const std::exception &) {
                    if (mode != messages)
                        throw;
                    // Provider failures are tool results. Never relay exception
                    // text, credentials or provider response bodies.
                    search_results = {{"type", "web_search_tool_result_error"},
                                      {"error_code", "unavailable"}};
                }
                if (tail == Chat::Tail::fresh || tail == Chat::Tail::after_system)
                    req.message("assistant", "");
                auto &assistant = req.history.back();
                auto &text = assistant["content"];
                text = (text.is_null() ? Str{} : text.get<Str>()) + out.answer;
                assistant["tool_calls"].push_back(calls.calls.front());
                req.history.push_back({{"role", "tool"},
                                       {"tool_call_id", calls.calls[0]["id"]},
                                       {"content", search_results.dump()}});
                if (req.output.parallel) {
                    std::erase_if(req.tools.get_ref<Json::array_t &>(),
                                  [](auto &t) { return t["function"]["name"] == "web_search"; });
                    std::erase_if(req.rendered_tools.get_ref<nlohmann::ordered_json::array_t &>(),
                                  [](auto &t) { return t["function"]["name"] == "web_search"; });
                    req.validators.erase("web_search");
                } else {
                    // The server lookup consumed the one permitted call.
                    req.tools.clear();
                    req.rendered_tools.clear();
                    req.validators.clear();
                    req.guided_tools.clear();
                }
                req.search = false;
                req.force_search = false;
                prior.add(j, prompt, out.reasoning_tokens);
                continue;
            }
            if (stream) {
                Output replay(sink, req.output, mode, true, id, model, prompt);
                replay.reasoning_tokens = out.reasoning_tokens;
                replay.start();
                replay.text(true, out.thought);
                replay.text(false, out.answer);
                int idx = 0;
                for (auto &c : calls.calls)
                    replay.tool(idx++, c.at("function"));
                return replay.finish(calls.calls, j, pending.matched);
            }
        }
        auto result = out.finish(calls.calls, j, pending.matched, prior);
        if (mode == chat) {
            if (!thinking)
                ++chat_reasoning_off;
            else if (out.thought.find_first_not_of(" \t\r\n\f\v") != Str::npos)
                ++chat_reasoning_text;
            else if (immediate_close)
                ++chat_reasoning_immediate_close;
            else
                ++chat_reasoning_blank;
        }
        return result;
    }
}
} // namespace cordite
