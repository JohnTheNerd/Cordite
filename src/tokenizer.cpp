#include "model.hpp"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <fstream>
#include <nlohmann/json.hpp>
#include <pcre2.h>
#include <queue>
#include <tuple>
#include <unordered_map>

namespace cordite {
static std::string bytes(const std::string &token) {
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    unsigned v = 0, bits = 0;
    for (char c : token) {
        if (c == '=')
            break;
        auto i = alphabet.find(c);
        require(i != alphabet.npos, "Invalid tokenizer base64");
        v = (v << 6) | i;
        bits += 6;
        if (bits >= 8)
            out.push_back(char(v >> (bits -= 8)));
    }
    return out;
}
struct Tokenizer::Impl {
    std::vector<std::string> tokens;
    std::unordered_map<std::string, int> ranks;
    std::unordered_map<std::string, int> controls;
    std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> regex{nullptr, pcre2_code_free};
    void piece(std::string s, std::vector<int> &out) const {
        if (auto it = ranks.find(s); it != ranks.end()) {
            out.push_back(it->second);
            return;
        }
        // Queue adjacent pairs by merge rank, breaking ties at the leftmost byte.
        using Pair = std::tuple<int, int, int, int>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> queue;
        int n = s.size();
        std::vector<int> next(n + 1), prev(n + 1);
        for (int i = 0; i <= n; i++) {
            next[i] = i + 1;
            prev[i] = i - 1;
        }
        auto push = [&](int i) {
            if (i < 0 || next[i] >= n)
                return;
            int j = next[i], k = next[j];
            auto it = ranks.find(s.substr(i, k - i));
            if (it != ranks.end())
                queue.emplace(it->second, i, j, k);
        };
        for (int i = 0; i < n; i++)
            push(i);
        while (!queue.empty()) {
            auto [rank, i, j, k] = queue.top();
            queue.pop();
            if (next[i] != j || next[j] != k)
                continue;
            next[i] = k;
            prev[k] = i;
            next[j] = -1;
            push(prev[i]);
            push(i);
        }
        for (int i = 0; i < n; i = next[i])
            out.push_back(ranks.at(s.substr(i, next[i] - i)));
    }
};
Tokenizer::Tokenizer(const std::string &dir) : impl(std::make_shared<Impl>()) {
    auto &b = *impl;
    std::ifstream in(dir + "/tiktoken.model");
    int id;
    std::string tok;
    while (in >> tok >> id) {
        require(id == int(b.tokens.size()) && id < eos, "Invalid tokenizer rank");
        b.tokens.push_back(bytes(tok));
        require(b.ranks.emplace(b.tokens.back(), id).second, "Duplicate token");
    }
    require(b.tokens.size() == eos, "Incomplete tokenizer vocabulary");
    auto cfg =
        nlohmann::json::parse(std::ifstream(dir + "/tokenizer_config.json")).at("added_tokens_decoder");
    for (id = eos; id < vocab; id++) {
        auto key = std::to_string(id);
        tok = cfg.contains(key) ? cfg.at(key).at("content").get<std::string>()
                                : "<|reserved_token_" + key + "|>";
        require(!tok.empty() && tok[0] == '<' && tok.back() == '>' &&
                    b.controls.emplace(tok, id).second,
                "Unsupported control token");
        b.tokens.push_back(tok);
    }
    // Qwen4 pre-tokenization, with Unicode categories and case-folded contractions.
    auto pat =
        R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
    int error;
    PCRE2_SIZE off;
    b.regex.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pat), PCRE2_ZERO_TERMINATED,
                                PCRE2_UTF | PCRE2_UCP, &error, &off, nullptr));
    require(bool(b.regex), "Invalid pre-tokenizer expression");
}
std::string Tokenizer::decode(int id) const {
    return impl->tokens.at(id);
}
std::vector<int> Tokenizer::encode(const std::string &text, bool special) const {
    require(text.size() <= 16 * 1024 * 1024, "Input too large");
    std::vector<int> out;
    auto &b = *impl;
    std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> data(
        pcre2_match_data_create_from_pattern(b.regex.get(), nullptr), pcre2_match_data_free);
    auto plain = [&](size_t start, size_t end) {
        auto ptr = reinterpret_cast<PCRE2_SPTR>(text.data() + start);
        size_t pos = 0;
        while (pos < end - start) {
            int rc = pcre2_match(b.regex.get(), ptr, end - start, pos,
                                 PCRE2_ANCHORED | (pos ? PCRE2_NO_UTF_CHECK : 0), data.get(), nullptr);
            require(rc > 0, "Invalid UTF-8 or pre-tokenizer failure");
            auto m = pcre2_get_ovector_pointer(data.get());
            b.piece(text.substr(start + pos, m[1] - pos), out);
            pos = m[1];
        }
    };
    size_t from = 0;
    if (special) {
        for (size_t pos = 0; (pos = text.find('<', pos)) != text.npos; pos++) {
            auto end = text.find('>', pos);
            if (end == text.npos)
                break;
            if (end - pos > 128)
                continue;
            auto it = b.controls.find(text.substr(pos, end - pos + 1));
            if (it == b.controls.end())
                continue;
            plain(from, pos);
            out.push_back(it->second);
            from = end + 1;
            pos = end;
        }
    }
    plain(from, text.size());
    return out;
}
} // namespace cordite
