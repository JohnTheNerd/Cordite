#pragma once
#include "service.hpp"
#include <ctime>
namespace cordite {
enum class Protocol { chat, completion, responses, messages, native };
// Accumulate both model passes for a server-side tool round trip.
// Never attribute cached tokens, queue waits or tool latency to prefill work.
struct Usage {
    int prompt = 0, cached = 0, written = 0, generated = 0, decoded = 0, reasoning = 0;
    double prefill = 0, decode = 0, ttft = 0;
    void add(const Job &j, int inputs, int reasoning_tokens) {
        auto seconds = [](Time::duration d) { return std::chrono::duration<double>(d).count(); };
        if (!generated)
            ttft = seconds(j.first - j.start);
        prompt += inputs;
        cached += j.cached;
        written += j.cache_written;
        reasoning += reasoning_tokens;
        generated += j.generated;
        decoded += std::max(0, j.generated - 1);
        if (inputs > j.cached)
            prefill += seconds(j.first - j.admitted);
        if (j.generated > 1)
            decode += seconds(j.end - j.first);
    }
    Json rates() const {
        double tps = decode > 0 ? decoded / decode : 0.;
        return {{"prefill_tokens_per_second", prefill > 0 ? (prompt - cached) / prefill : 0.},
                {"decode_tokens_per_second", tps},
                {"completion_tokens_per_second", tps},
                {"time_to_first_token", ttft}};
    }
};
struct OutputOptions {
    bool include_usage = true, omit_thinking = false, include_sources = false;
    bool parallel = true;
    Json tools = Json::array();
    std::string choice = "auto";
};
struct Output {
    Sink &sink;
    const OutputOptions &options;
    Protocol mode;
    bool stream;
    std::string id, model;
    int prompt, generated = 0, cached = 0, sequence = 0, reasoning_tokens = 0;
    long created = std::time(nullptr);
    Json blocks = Json::array();
    bool searched = false;
    std::string answer, thought;
    std::vector<int> ids;
    using enum Protocol;
    Output(Sink &sink, const OutputOptions &options, Protocol mode, bool stream,
           std::string id, std::string model, int prompt)
        : sink(sink), options(options), mode(mode), stream(stream), id(id), model(model), prompt(prompt) {}
    void event(std::string name, Json fields) {
        if (!stream)
            return;
        if (!name.empty())
            fields["type"] = name;
        if (mode == responses)
            fields["sequence_number"] = sequence++;
        sink.send(name, fields.dump(-1, ' ', false, Json::error_handler_t::replace));
    }
    Json envelope() const {
        return {{"id", id},
                {"model", model},
                {"created", created},
                {"object", mode == completion ? "text_completion"
                           : stream           ? "chat.completion.chunk"
                                              : "chat.completion"}};
    }
    void chunk(Json delta, Json reason = nullptr) {
        if (!stream)
            return;
        auto out = envelope();
        if (mode == chat && options.include_usage)
            out["usage"] = nullptr;
        out["choices"] = Json::array(
            {{{"index", 0}, {mode == chat ? "delta" : "text", delta}, {"finish_reason", reason}}});
        event("", out);
    }
    Json message() const {
        return {{"id", id},
                {"model", model},
                {"type", "message"},
                {"role", "assistant"},
                {"content", blocks},
                {"stop_reason", nullptr},
                {"stop_sequence", nullptr},
                {"usage", {{"input_tokens", prompt}, {"output_tokens", generated}}}};
    }
    Json response(std::string state) const {
        return {{"id", id},        {"model", model},  {"object", "response"}, {"created_at", created},
                {"status", state}, {"output", blocks}, {"tools", options.tools},
                {"tool_choice", options.choice}, {"parallel_tool_calls", options.parallel}};
    }
    void start() {
        if (!stream)
            return;
        sink.begin();
        if (mode == chat)
            chunk({{"role", "assistant"}});
        if (mode == messages)
            event("message_start", {{"message", message()}});
        if (mode == responses)
            for (auto e : {"response.created", "response.in_progress"})
                event(e, {{"response", response("in_progress")}});
    }
    std::string kind;
    void close() {
        if (kind.empty())
            return;
        int i = int(blocks.size()) - 1;
        if (mode == messages)
            event("content_block_stop", {{"index", i}});
        if (mode == responses) {
            auto &b = blocks.back();
            Json details = {{"output_index", i}, {"item_id", b.at("id")}};
            if (kind == "tool") {
                details["arguments"] = b.at("arguments");
                event("response.function_call_arguments.done", details);
            } else if (kind == "text") {
                details["content_index"] = 0;
                details["text"] = b["content"][0]["text"];
                details["logprobs"] = Json::array();
                event("response.output_text.done", details);
                details.erase("logprobs");
                details.erase("text");
                details["part"] = b["content"][0];
                event("response.content_part.done", details);
            } else {
                details["summary_index"] = 0;
                details["text"] = b["summary"][0]["text"];
                event("response.reasoning_summary_text.done", details);
            }
            b["status"] = "completed";
            event("response.output_item.done", {{"output_index", i}, {"item", b}});
        }
        kind.clear();
    }
    void block(std::string type, std::string name = {}, std::string call = {}) {
        if (kind == type && type != "tool")
            return;
        close();
        kind = type;
        int i = blocks.size();
        if (mode == messages) {
            Json b = {{"type", type}, {type, ""}};
            if (type == "tool")
                b = {{"type", "tool_use"}, {"name", name}, {"id", call}, {"input", Json::object()}};
            blocks.push_back(b);
            event("content_block_start", {{"index", i}, {"content_block", b}});
        } else {
            Json b = {{"id", id + "_" + std::to_string(i)}, {"status", "in_progress"}};
            if (type == "tool")
                b.update(Json{
                    {"type", "function_call"}, {"name", name}, {"call_id", call}, {"arguments", ""}});
            else if (type == "text")
                b.update(Json{{"type", "message"}, {"role", "assistant"}, {"content", Json::array()}});
            else
                b.update(Json{{"type", "reasoning"}, {"summary", Json::array()}});
            event("response.output_item.added", {{"output_index", i}, {"item", b}});
            if (type == "text") {
                Json part = {{"type", "output_text"}, {"text", ""}, {"annotations", Json::array()}};
                b["content"].push_back(part);
                event(
                    "response.content_part.added",
                    {{"output_index", i}, {"item_id", b["id"]}, {"content_index", 0}, {"part", part}});
            } else if (type != "tool")
                b["summary"].push_back({{"type", "summary_text"}, {"text", ""}});
            blocks.push_back(b);
        }
    }
    Json native_result() const {
        return {{"text", answer},
                {"output_ids", ids},
                {"meta_info",
                 {{"id", id},
                  {"prompt_tokens", prompt},
                  {"completion_tokens", generated},
                  {"cached_tokens", cached}}}};
    }
    void text(bool reasoning, std::string piece) {
        if (piece.empty() || (reasoning && options.omit_thinking))
            return;
        (reasoning ? thought : answer) += piece;
        if (mode == chat)
            chunk({{reasoning ? "reasoning_content" : "content", piece}});
        else if (mode == completion)
            chunk(piece);
        else if (mode == native) {
            if (stream)
                event("", native_result());
        } else {
            auto type = reasoning ? "thinking" : "text";
            block(type);
            auto &b = blocks.back();
            int i = blocks.size() - 1;
            if (mode == messages) {
                b[type].get_ref<std::string &>() += piece;
                event("content_block_delta",
                      {{"index", i},
                       {"delta",
                        {{"type", reasoning ? "thinking_delta" : "text_delta"}, {type, piece}}}});
            } else {
                b[reasoning ? "summary" : "content"][0]["text"].get_ref<std::string &>() += piece;
                Json delta = {{"item_id", b["id"]}, {"output_index", i},
                              {reasoning ? "summary_index" : "content_index", 0}, {"delta", piece}};
                if (!reasoning)
                    delta["logprobs"] = Json::array();
                event(reasoning ? "response.reasoning_summary_text.delta"
                                : "response.output_text.delta", std::move(delta));
            }
        }
    }
    std::string call_id(int i) const { return "call_" + id + "_" + std::to_string(i); }
    void tool(int i, const Json &fn) {
        // Publish the same completed argument object on all three protocols.
        if (mode == chat) {
            if (stream) {
                Json call = {{"index", i}, {"id", call_id(i)}, {"type", "function"}, {"function", fn}};
                chunk({{"tool_calls", Json::array({call})}});
            }
            return;
        }
        block("tool", fn.at("name"), call_id(i));
        int idx = blocks.size() - 1;
        const auto &args = fn.at("arguments").get_ref<const std::string &>();
        if (mode == messages) {
            blocks.back()["input"] = Json::parse(args);
            event("content_block_delta",
                  {{"index", idx}, {"delta", {{"type", "input_json_delta"}, {"partial_json", args}}}});
        } else {
            blocks.back()["arguments"] = args;
            event("response.function_call_arguments.delta",
                  {{"item_id", blocks.back()["id"]}, {"output_index", idx}, {"delta", args}});
        }
        close();
    }
    // Messages clients consume the server call and the result as two linked
    // blocks. Only the model receives the provider's raw snippets.
    void web_search(const std::string &query, const Json &results) {
        searched = true;
        if (mode == responses) {
            // Replay the buffered lookup before the answer. Link each event
            // to the same output item and expose only requested source URLs.
            auto call = "ws_" + id;
            Json lookup = {{"id", call}, {"type", "web_search_call"}, {"status", "in_progress"},
                           {"action", {{"type", "search"}, {"query", query}}}};
            event("response.output_item.added", {{"output_index", 0}, {"item", lookup}});
            for (auto name : {"response.web_search_call.in_progress", "response.web_search_call.searching",
                              "response.web_search_call.completed"})
                event(name, {{"output_index", 0}, {"item_id", call}});
            if (options.include_sources) {
                auto &sources = lookup["action"]["sources"] = Json::array();
                for (const auto &entry : results)
                    sources.push_back({{"type", "url"}, {"url", entry.at("url")}});
            }
            lookup["status"] = "completed";
            blocks.push_back(lookup);
            event("response.output_item.done", {{"output_index", 0}, {"item", lookup}});
            return;
        }
        auto call = "srvtoolu_" + id;
        Json input = {{"query", query}};
        Json use = {{"type", "server_tool_use"}, {"name", "web_search"},
                    {"id", call}, {"input", Json::object()}};
        event("content_block_start", {{"index", 0}, {"content_block", use}});
        event("content_block_delta", {{"index", 0}, {"delta", {{"type", "input_json_delta"},
                                                              {"partial_json", input.dump()}}}});
        event("content_block_stop", {{"index", 0}});
        use["input"] = std::move(input);
        blocks.push_back(std::move(use));
        Json content = Json::array();
        if (results.is_array()) {
            for (const auto &entry : results)
                content.push_back({{"type", "web_search_result"}, {"url", entry.at("url")},
                                   {"title", entry.at("title")}, {"page_age", nullptr},
                                   {"encrypted_content", ""}});
        } else
            content = results;
        blocks.push_back({{"type", "web_search_tool_result"}, {"tool_use_id", call},
                          {"content", std::move(content)}});
        event("content_block_start", {{"index", 1}, {"content_block", blocks.back()}});
        event("content_block_stop", {{"index", 1}});
    }
    Json finish(Json calls, const Job &j, std::string stop, Usage totals = {}) {
        close();
        totals.add(j, prompt, reasoning_tokens);
        generated = totals.generated;
        cached = totals.cached;
        prompt = totals.prompt;
        Json usage = {{"prompt_tokens", prompt},
                      {"completion_tokens", generated},
                      {"total_tokens", prompt + generated},
                      {"prompt_tokens_details", {{"cached_tokens", cached}}}};
        if (mode == chat)
            usage["completion_tokens_details"] = {{"reasoning_tokens", totals.reasoning}};
        usage.update(totals.rates());
        std::string why = stop.empty() ? j.reason : "stop";
        Json out;
        if (mode == native) {
            out = native_result();
            out["meta_info"].update(usage);
            out["meta_info"]["kv_storage"] = j.sampling.long_kv ? "fp8_e5m2" : "bf16";
            out["meta_info"]["finish_reason"] = {{"type", why}};
            if (stream)
                event("", out);
        } else if (mode == messages) {
            out = message();
            out["usage"]["cached_tokens"] = cached;
            if (searched)
                out["usage"]["server_tool_use"] = {{"web_search_requests", 1}};
            out["usage"].update(totals.rates());
            Json delta = {{"stop_reason", !calls.empty()    ? "tool_use"
                                          : why == "length" ? "max_tokens"
                                          : stop.empty()    ? "end_turn"
                                                            : "stop_sequence"},
                          {"stop_sequence", stop.empty() ? Json(nullptr) : Json(stop)}};
            out.update(delta);
            event("message_delta", {{"delta", delta}, {"usage", out["usage"]}});
            event("message_stop", Json::object());
        } else if (mode == responses) {
            std::string state = why == "length" ? "incomplete" : "completed";
            out = response(state);
            out["usage"] = {{"input_tokens", prompt},
                            {"output_tokens", generated},
                            {"total_tokens", prompt + generated},
                            {"input_tokens_details", {{"cached_tokens", cached},
                                                      {"cache_write_tokens", totals.written}}},
                            {"output_tokens_details", {{"reasoning_tokens", totals.reasoning}}}};
            out["usage"].update(totals.rates());
            if (state == "incomplete")
                out["incomplete_details"] = {{"reason", "max_output_tokens"}};
            event("response." + state, {{"response", out}});
        } else {
            out = envelope();
            if (!calls.empty())
                why = "tool_calls";
            Json item = {{"index", 0}, {"finish_reason", why}};
            if (mode == chat) {
                Json msg = {{"role", "assistant"}, {"content", answer}};
                if (!thought.empty())
                    msg["reasoning_content"] = thought;
                if (!calls.empty())
                    msg["tool_calls"] = calls;
                item["message"] = msg;
            } else
                item["text"] = answer;
            out["choices"] = Json::array({item});
            out["usage"] = usage;
            chunk(mode == chat ? Json::object() : Json(""), why);
            if (stream && options.include_usage) {
                auto final = envelope();
                final["choices"] = Json::array();
                final["usage"] = usage;
                event("", final);
            }
        }
        if (stream && (mode == chat || mode == completion || mode == native))
            sink.send("", "[DONE]");
        return out;
    }
};
} // namespace cordite
