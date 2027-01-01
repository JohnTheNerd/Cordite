#pragma once
#include "scheduler.hpp"
#include "tools.hpp"
namespace cordite {
struct QueueFull {};
// Request diagnostics must never carry parser exceptions or client values.
struct RequestError : std::runtime_error {
    enum Kind {
        http, header_limit, body_limit, json, options, effort, stops, tools, tool_kind, tool_name,
        history, assistant_block, user_block, image, last_role, output_limit, sampling, format,
        render, context, generation, search, model, no_turn, role, system_position, count
    };
    struct Detail { const char *code, *message; };
    static constexpr Detail details[] = {
        {"request_http", "Could not read the HTTP request."},
        {"request_header_limit", "HTTP headers exceed the server limit."},
        {"request_body_limit", "Request body exceeds 16 MiB."},
        {"request_json", "Expected a JSON object with nesting depth at most 64."},
        {"request_options", "Invalid model, request ID or request options."},
        {"request_effort", "Invalid thinking or reasoning effort setting."},
        {"request_stops", "Invalid stop sequences. Use at most 16 nonempty strings up to 256 bytes each."},
        {"request_tools", "Invalid tools. Supply an array of tool definitions for this endpoint."},
        {"request_tool_kind", "Unsupported tool type. Supply client functions or a supported search tool."},
        {"request_tool_name", "Tool names must be nonempty, unique and free of markup."},
        {"request_history", "Invalid message history or content block fields."},
        {"request_assistant_block", "Unsupported assistant content block in history."},
        {"request_user_block", "Unsupported user content block in history."},
        {"request_image", "Image input is unavailable, invalid or exceeds a limit."},
        {"request_last_role", "Supply a user message, tool result or Messages assistant prefix."},
        {"request_output_limit", "Invalid output limit. Supply a positive integer within the context limit."},
        {"request_sampling", "Invalid or unsupported sampling settings."},
        {"request_format", "Check the output schema, active tools, assistant prefix and reasoning mode."},
        {"request_render", "Could not render the prompt. Check roles, content and context length."},
        {"request_context", "No room for generation or invalid cache settings."},
        {"request_generation", "Generation or response delivery failed."},
        {"request_search", "Could not complete the built-in search."},
        {"request_model", "Unknown model"},
        {"request_no_turn", "Messages requires a conversational turn. System instructions alone are insufficient."},
        {"request_role", "Unsupported message role."},
        {"request_system_position", "Place a system reminder after a user turn or tool result."}
    };
    static_assert(std::size(details) == count);
    Kind kind;
    explicit RequestError(Kind k) : std::runtime_error(details[k].message), kind(k) {}
};
struct Settings {
    std::string host = "127.0.0.1", model = "qwen4-35b-a3b", secret, effort = "off";
    std::vector<std::string> aliases, image_hosts;
    int port = 5000, slots = 8;
    bool accept_any_model_name = true;
    bool prefix_cache = false;
    bool extended = false, vision = false, search = false, remote_images = false;
    bool fp8_engrams = false;
    DraftVocab draft_vocab = DraftVocab::adaptive;
    size_t compressed_bytes = 0;
    size_t host_rows = 0;
};
std::string request_effort(const Json &body, std::string fallback);
Sampling request_sampling(const Json &params, bool thinking);
struct Image {
    int h = 0, w = 0;
    std::shared_ptr<void> embeddings;
};
struct Vision {
    virtual ~Vision() = default;
    virtual Image encode(const std::string &bytes) = 0;
};
struct Pixels {
    int h, w;
    std::vector<uint8_t> data;
};
Pixels decode_image(const std::string &);
std::unique_ptr<Vision> make_vision(const Catalog &, int device = 0);
std::string image_data(const std::string &, const Settings &);
Json brave_search(const std::string &);
void constrain_json(Job &, const Tokenizer &, Json schema, bool thinking = false);
struct Sink {
    virtual ~Sink() = default;
    virtual bool disconnected() = 0;
    virtual void begin() = 0;
    virtual void send(const std::string &event, const std::string &data) = 0;
};
struct Api {
    const Settings &cfg;
    const Tokenizer &tok;
    Scheduler &engine;
    Vision *vision;
    std::function<Json(const std::string &)> search = brave_search;
    decltype(&constrain_tools) guide_tools = constrain_tools;
    std::mutex guard{};
    std::map<std::string, std::weak_ptr<Job>> active{};
    std::array<std::atomic<uint64_t>, ToolError::count> tool_errors{};
    std::array<std::atomic<uint64_t>, RequestError::count> request_errors{};
    std::atomic<uint64_t> messages_received{}, messages_completed{}, messages_empty_limit{},
        messages_continued{}, messages_after_system{};
    std::atomic<uint64_t> chat_reasoning_off{}, chat_reasoning_text{},
        chat_reasoning_immediate_close{}, chat_reasoning_blank{};
    Json handle(const std::string &route, Json body, Sink &sink,
                nlohmann::ordered_json original_tools = nullptr);
  private:
    Json process(const std::string &, Json, Sink &, nlohmann::ordered_json, RequestError::Kind &);
};
int serve(const Settings &, const Tokenizer &, Scheduler &, Vision *);
} // namespace cordite
