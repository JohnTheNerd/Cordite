#pragma once
#include "model.hpp"
#include <nlohmann/json.hpp>

namespace cordite {
constexpr int think_open = 248068, think_close = 248069;
struct Chat {
    enum class Tail { fresh, after_system, continue_thinking, continue_answer };
    const Tokenizer &tok;
    std::string effort;
    Chat(const Tokenizer &, std::string);
    std::vector<int> render(const nlohmann::json &messages,
                            const nlohmann::ordered_json &tools = nlohmann::ordered_json::array(),
                            const std::vector<int> &images = {}, Tail tail = Tail::fresh) const;
};

// The generation prompt already supplied the first <think>. In off mode
// it supplied its closing control too. Ordinary BPE text never changes state.
struct ChatOutput {
    enum class Channel { ignored, answer, reasoning };
    bool enabled, thinking, stopped = false;
    std::string content, reasoning;
    explicit ChatOutput(bool enabled) : enabled(enabled), thinking(enabled) {}
    Channel push(int id) {
        if (stopped)
            return Channel::ignored;
        if (id == eos || id == im_end)
            stopped = true;
        else if (id == think_open)
            thinking = true;
        else if (id == think_close)
            thinking = false;
        else if (!thinking)
            return Channel::answer;
        else if (enabled)
            return Channel::reasoning;
        return Channel::ignored;
    }
    void collect(const Tokenizer &, int id);
    nlohmann::json result() const;
};
} // namespace cordite
