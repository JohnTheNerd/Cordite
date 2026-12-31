#include "tools.hpp"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

namespace cordite {
namespace {
// Qwen accepts historical reasoning as text or an ordered list of text
// parts. Join before trimming so whitespace at part boundaries survives.
std::string reasoning_text(const Json &value) {
    if (value.is_string())
        return value.get<std::string>();
    require(value.is_array(), "Expected reasoning text or text parts");
    std::string text;
    for (const auto &part : value) {
        if (part.is_string()) {
            text += part.get_ref<const std::string &>();
        } else {
            require(part.is_object() && part.value("type", "text") == "text",
                    "Expected a reasoning text part");
            text += part.at("text").get_ref<const std::string &>();
        }
    }
    return text;
}
// Match the checkpoint encoder's Python str.strip(), including Unicode
// separators and the four C0 separators excluded from Unicode White_Space.
std::string trim(const std::string &text) {
    static const auto regex = [] {
        int error;
        PCRE2_SIZE pos;
        auto ptr = reinterpret_cast<PCRE2_SPTR>(R"(\A[\s\x1c-\x1f]*+()(?s:.*[^\s\x1c-\x1f])?)");
        return std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)>(
            pcre2_compile(ptr, PCRE2_ZERO_TERMINATED, PCRE2_UTF | PCRE2_UCP, &error, &pos, nullptr),
            pcre2_code_free);
    }();
    require(bool(regex), "Invalid whitespace pattern");
    auto ptr = reinterpret_cast<PCRE2_SPTR>(text.data());
    std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
        pcre2_match_data_create_from_pattern(regex.get(), nullptr), pcre2_match_data_free);
    require(match && pcre2_match(regex.get(), ptr, text.size(), 0, 0, match.get(), nullptr) > 0,
            "Invalid chat text");
    auto offsets = pcre2_get_ovector_pointer(match.get());
    size_t start = offsets[2], end = offsets[1];
    return text.substr(start, end - start);
}
} // namespace

Chat::Chat(const Tokenizer &tok, std::string effort) : tok(tok), effort(std::move(effort)) {
    require(this->effort == "off" || this->effort == "low" || this->effort == "high" ||
                this->effort == "xhigh",
            "Invalid reasoning effort");
    require(tok.decode(think_open) == "<think>" && tok.decode(think_close) == "</think>" &&
                tok.decode(im_end) == "<|im_end|>" && tok.decode(eos) == "<|endoftext|>",
            "Unexpected checkpoint chat controls");
}

std::vector<int> Chat::render(const Json &messages, const nlohmann::ordered_json &tools,
                              const std::vector<int> &images, Tail tail) const {
    require(messages.is_array() && !messages.empty(), "Expected a nonempty array of messages");
    const auto &last = messages.back().at("role");
    bool continuing_turn = tail == Tail::continue_answer || tail == Tail::continue_thinking;
    require(continuing_turn ? last == "assistant"
            : tail == Tail::after_system ? last == "system"
                                         : last == "user" || last == "tool",
            "Unexpected final message role");
    std::vector<int> result;
    auto append = [&](const std::string &text, bool control = false) {
        auto ids = tok.encode(text, control);
        require(result.size() + ids.size() <= long_limit, "Chat exceeds context limit");
        result.insert(result.end(), ids.begin(), ids.end());
    };
    append("<|im_start|>system\n", true);
    append("Reasoning effort is set to " + effort + ".");
    if (!tools.empty()) {
        require(tools.is_array(), "Invalid tool list");
        append("\n\n", true);
        append("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou "
               "are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
               true);
        for (auto &tool : tools) {
            require(tool.at("type") == "function" && tool.at("function").at("name").is_string(),
                    "Invalid tool definition");
            append(tool_json(tool));
            append("\n", true);
        }
        append("</tools>\n\nIf you choose to call a function, use exactly this format:\n", true);
        append("<tool_call>\n", true);
        append("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</"
               "parameter>\n</function>\n");
        append("</tool_call>", true);
    }
    append("<|im_end|>\n", true);
    size_t image = 0;
    // Tool results can finish out of order. Restore the order of their call IDs.
    std::vector<const Json *> ordered;
    std::map<std::string, size_t> ids;
    for (size_t i = 0; i < messages.size();) {
        auto &m = messages.at(i);
        if (m.at("role") != "tool") {
            ids.clear();
            if (m.contains("tool_calls"))
                for (auto &call : m.at("tool_calls"))
                    if (call.contains("id"))
                        ids.emplace(call.at("id").get<std::string>(), ids.size());
            ordered.push_back(&m);
            i++;
            continue;
        }
        size_t begin = i;
        while (i < messages.size() && messages.at(i).at("role") == "tool")
            ordered.push_back(&messages.at(i++));
        auto rank = [&](const Json *v) {
            auto it = ids.find(v->value("tool_call_id", ""));
            return it == ids.end() ? ids.size() : it->second;
        };
        std::stable_sort(ordered.begin() + begin, ordered.end(),
                         [&](auto a, auto b) { return rank(a) < rank(b); });
    }
    for (const auto *item : ordered) {
        const auto &message = *item;
        auto role = message.at("role").get<std::string>();
        if (role == "developer")
            role = "system";
        require(role == "user" || role == "assistant" || role == "system" || role == "tool",
                "Unsupported role");
        for (auto &[key, _] : message.items())
            require(key == "role" || key == "content" ||
                        (role == "assistant" && (key == "reasoning_content" || key == "reasoning" ||
                                                 key == "tool_calls")) ||
                        (role == "tool" && key == "tool_call_id") || key == "name",
                    "Unexpected message field");
        append("<|im_start|>" + role + "\n", true);
        auto content = message.value("content", Json(nullptr));
        if (role == "assistant") {
            const bool continuing = continuing_turn && item == &messages.back();
            append("<think>", true);
            auto field = message.contains("reasoning_content") ? "reasoning_content" : "reasoning";
            if (message.contains(field) && !message.at(field).is_null()) {
                auto thought = reasoning_text(message.at(field));
                append(continuing && tail == Tail::continue_thinking ? thought : trim(thought));
            }
            // Preserve the exact prefix, including spaces. The model supplies
            // the rest of this turn, so neither close it nor start a new one.
            if (continuing && tail == Tail::continue_thinking)
                break;
            append("</think>", true);
            if (!content.is_null()) {
                const auto &text = content.get_ref<const std::string &>();
                append(continuing ? text : trim(text));
            }
            if (message.contains("tool_calls"))
                for (auto &call : message.at("tool_calls")) {
                    append("<tool_call>\n", true);
                    append(tool_body(call));
                    append("</tool_call>", true);
                }
            if (continuing)
                break;
        } else if (content.is_array()) {
            for (auto &part : content) {
                if (part.at("type") == "text")
                    append(part.at("text").get<std::string>());
                else {
                    require(role == "user" && part.at("type") == "image" && image < images.size(),
                            "Unexpected image");
                    append("<|vision_start|>", true);
                    int count = images[image++];
                    require(count > 0 && result.size() + count < long_limit, "Invalid image length");
                    result.insert(result.end(), count, 248056);
                    append("<|vision_end|>", true);
                }
            }
        } else
            append(content.get<std::string>());
        if (role == "tool")
            append("\n", true);
        append("<|im_end|>\n", true);
    }
    require(image == images.size(), "Missing image");
    if (continuing_turn)
        return result;
    append("<|im_start|>assistant\n<think>", true);
    if (effort == "off")
        append("</think>", true);
    return result;
}
void ChatOutput::collect(const Tokenizer &tok, int id) {
    auto channel = push(id);
    if (channel == Channel::answer)
        content += tok.decode(id);
    else if (channel == Channel::reasoning)
        reasoning += tok.decode(id);
}
nlohmann::json ChatOutput::result() const {
    nlohmann::json out{{"content", content}, {"incomplete_reasoning", thinking}};
    if (enabled)
        out["reasoning_content"] = reasoning;
    return out;
}
} // namespace cordite
