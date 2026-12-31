#pragma once
#include "chat.hpp"
#include <functional>
#include <map>
#include <set>
namespace cordite {
using Json = nlohmann::json;
constexpr int call_start = 248058, call_end = 248059;
// Only fixed diagnostic strings may cross the HTTP boundary.
struct ToolError : std::runtime_error {
    enum Kind { history, malformed, incomplete, truncated, unknown, duplicate, missing, type,
                search, schema, choice, count };
    static constexpr const char *codes[count] = {
        "tool_history", "tool_format", "tool_incomplete", "tool_truncated",
        "tool_undeclared", "tool_duplicate_argument", "tool_missing_argument", "tool_argument_type",
        "tool_search_unsupported", "tool_schema", "tool_choice_unsupported"};
    static constexpr const char *messages[count] = {
        "Invalid tool call in chat history. Retry from the turn before the failed call.",
        "The model generated malformed tool markup.",
        "Generation stopped before the tool call closed. Check stop settings or retry.",
        "The output token limit interrupted a tool call. Increase the output limit or retry.",
        "The model requested a tool that was not offered in this request.",
        "The model repeated an argument in one tool call.",
        "The model omitted a required tool argument.",
        "The model generated a tool argument with the wrong type.",
        "Built-in search is unavailable for this request. Use web_search or web_search_preview "
        "with Responses, or web_search_20250305 with Messages, on a search-enabled server.",
        "Invalid or unsupported strict tool schema. Check strict placement, required fields "
        "and additionalProperties.",
        "Unsupported tool choice. Use auto or none, or force a single Messages web search tool."};
    Kind kind;
    explicit ToolError(Kind k) : std::runtime_error(messages[k]), kind(k) {}
};
// Function and parameter names appear verbatim inside the checkpoint's tags.
inline bool valid_tool_name(const std::string &name) {
    return !name.empty() && name.find_first_of("<>\r\n") == name.npos;
}
std::string tool_body(const Json &call);
std::string tool_json(const nlohmann::ordered_json &);
struct Job;
void constrain_tools(Job &, const Tokenizer &, const Json &, const std::set<std::string> &guided,
                     bool thinking);
using ToolValidator = std::function<void(const Json &)>;
using ToolValidators = std::map<std::string, ToolValidator>;
ToolValidator compile_tool_schema(const Json &schema, bool messages);
struct ToolParser {
    const Json &tools;
    const ToolValidators &validators;
    std::string buffer, name;
    const Json *schema = nullptr;
    nlohmann::ordered_json args = nlohmann::ordered_json::object();
    Json calls = Json::array();
    bool active = false;
    ToolParser(const Json &tools, const ToolValidators &validators)
        : tools(tools), validators(validators) {}
    bool push(int id, const std::string &text);
};
} // namespace cordite
