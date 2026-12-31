#include "service.hpp"
#include <algorithm>
#include <numeric>
#include <set>
namespace cordite {
namespace {
// A compact prefix recognizer for JSON and a conservative schema subset.
// Typed objects use a fixed key order. Reject unsupported constraints up front.
void validate(const Json &s, int depth = 0) {
    require(depth < 16 && s.is_object(), "Invalid schema");
    for (auto &[key, value] : s.items())
        require(key == "type" || key == "properties" || key == "required" || key == "items" ||
                    key == "enum" || key == "const" || key == "title" || key == "description" ||
                    key == "additionalProperties" || key == "minItems" || key == "maxItems",
                "Unsupported schema constraint");
    if (s.contains("enum") || s.contains("const")) {
        require(!(s.contains("enum") && s.contains("const")) && !s.contains("required") &&
                    !s.contains("additionalProperties") && !s.contains("properties") &&
                    !s.contains("items") && !s.contains("minItems") && !s.contains("maxItems"),
                "Invalid enumeration");
        auto variants = s.contains("enum") ? s.at("enum") : Json::array({s.at("const")});
        require(variants.is_array() && !variants.empty() && variants.size() <= 128,
                "Invalid enumeration");
        for (auto &v : variants) {
            auto type = s.value("type", "");
            require(type.empty() || type == v.type_name() ||
                        (type == "integer" && v.is_number_integer()),
                    "Invalid enumeration member");
        }
        return;
    }
    auto t = s.value("type", "");
    require(t == "object" || t == "array" || t == "number" || t == "integer" || t == "string" ||
                t == "boolean" || t == "null",
            "Invalid schema type");
    if (s.contains("additionalProperties"))
        require(s.at("additionalProperties").is_boolean(), "Unsupported additional properties");
    if (t == "object") {
        auto p = s.value("properties", Json::object());
        require(p.is_object(), "Invalid properties");
        for (auto &v : p)
            validate(v, depth + 1);
        if (s.contains("required")) {
            require(s.at("required").is_array(), "Invalid required");
            for (auto &v : s.at("required"))
                require(v.is_string() && p.contains(v.get<std::string>()), "Missing property");
        }
    }
    if (t == "array") {
        if (s.contains("items"))
            validate(s.at("items"), depth + 1);
        int lo = s.value("minItems", 0), hi = s.value("maxItems", 65536);
        require(lo >= 0 && hi >= lo && hi <= 65536, "Invalid array limits");
    }
}
struct Parse {
    std::string_view text;
    size_t i = 0;
    enum State { partial, bad };
    char peek() {
        if (i == text.size())
            throw partial;
        return text[i];
    }
    void take(char c) {
        if (peek() != c)
            throw bad;
        ++i;
    }
    void literal(std::string_view s) {
        for (char c : s)
            take(c);
    }
    void string() {
        take('"');
        for (;;) {
            unsigned char c = peek();
            ++i;
            if (c == '"')
                return;
            if (c < 32)
                throw bad;
            if (c == '\\') {
                char e = peek();
                ++i;
                if (e == 'u') {
                    for (int k = 0; k < 4; k++) {
                        if (!std::isxdigit((unsigned char)peek()))
                            throw bad;
                        ++i;
                    }
                } else if (std::string_view("\"\\/bfnrt").find(e) == std::string_view::npos)
                    throw bad;
            } else if (c >= 128) {
                int n = c >= 194 && c <= 223   ? 1
                        : c >= 224 && c <= 239 ? 2
                        : c >= 240 && c <= 244 ? 3
                                               : 0;
                if (!n)
                    throw bad;
                for (int j = 0; j < n; j++) {
                    unsigned char d = peek();
                    if ((d & 192) != 128 || (!j && ((c == 224 && d < 160) || (c == 237 && d > 159) ||
                                                    (c == 240 && d < 144) || (c == 244 && d > 143))))
                        throw bad;
                    i++;
                }
            }
        }
    }
    void digits() {
        if (peek() < '0' || peek() > '9')
            throw bad;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9')
            i++;
    }
    void value(const Json *schema, int depth) {
        if (depth > 32)
            throw bad;
        if (schema && (schema->contains("enum") || schema->contains("const"))) {
            if (schema->contains("const")) {
                literal(schema->at("const").dump());
                return;
            }
            bool prefix = false;
            size_t best = 0;
            for (auto &v : schema->at("enum")) {
                auto token = v.dump();
                auto rem = text.substr(i);
                if (rem.starts_with(token))
                    best = std::max(best, token.size());
                else if (token.starts_with(rem))
                    prefix = true;
            }
            if (prefix)
                throw partial;
            if (!best)
                throw bad;
            i += best;
            return;
        }
        char c = peek();
        std::string t = schema ? schema->at("type").get<std::string>() : "";
        if (!schema)
            t = c == '{'               ? "object"
                : c == '['             ? "array"
                : c == '"'             ? "string"
                : c == 'n'             ? "null"
                : c == 'f' || c == 't' ? "boolean"
                                       : "number";
        if (t == "object") {
            take('{');
            if (schema &&
                (schema->contains("properties") || !schema->value("additionalProperties", true))) {
                bool first = true;
                if (schema->contains("properties"))
                    for (auto &[k, v] : schema->at("properties").items()) {
                        if (!first)
                            take(',');
                        first = false;
                        literal(Json(k).dump());
                        take(':');
                        value(&v, depth + 1);
                    }
            } else if (peek() != '}') {
                for (;;) {
                    string();
                    take(':');
                    value(nullptr, depth + 1);
                    if (peek() == '}')
                        break;
                    take(',');
                }
            }
            take('}');
        } else if (t == "array") {
            take('[');
            int n = 0;
            while (peek() != ']' || (schema && n < schema->value("minItems", 0))) {
                if (schema && n >= schema->value("maxItems", 65536))
                    throw bad;
                if (n++)
                    take(',');
                value(schema && schema->contains("items") ? &schema->at("items") : nullptr, depth + 1);
            }
            take(']');
        } else if (t == "boolean")
            literal(c == 't' ? "true" : "false");
        else if (t == "null")
            literal("null");
        else if (t == "string")
            string();
        else {
            if (peek() == '-')
                ++i;
            if (peek() == '0')
                i++;
            else
                digits();
            if (t == "number" && i < text.size() && text[i] == '.') {
                i++;
                digits();
            }
            if (t == "number" && i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
                i++;
                if (peek() == '+' || peek() == '-')
                    i++;
                digits();
            }
        }
    }
};
struct Grammar {
    const Tokenizer &tok;
    Json schema;
    std::string text;
    bool thinking;
    int check() {
        Parse p{text};
        try {
            p.value(&schema, 0);
        } catch (Parse::State state) {
            return state == Parse::partial ? 1 : 0;
        }
        return p.i == text.size() && Json::accept(text) ? 2 : 0;
    }
    void mask(std::vector<float> &logits, int k) {
        auto allowed = [&](const std::string &part) {
            size_t n = text.size();
            text += part;
            bool ok = check() != 0;
            text.resize(n);
            return ok;
        };
        std::vector<int> ids(eos);
        std::iota(ids.begin(), ids.end(), 0);
        auto cmp = [&](int a, int b) { return logits[a] == logits[b] ? a > b : logits[a] < logits[b]; };
        std::make_heap(ids.begin(), ids.end(), cmp);
        std::vector<std::pair<int, float>> winners;
        int first[256] = {};
        while (!ids.empty() && int(winners.size()) < k) {
            std::pop_heap(ids.begin(), ids.end(), cmp);
            int id = ids.back();
            ids.pop_back();
            auto piece = tok.decode(id);
            if (piece.empty())
                continue;
            auto &can = first[(unsigned char)piece[0]];
            if (!can)
                can = allowed(piece.substr(0, 1)) ? 1 : -1;
            if (can > 0 && allowed(piece))
                winners.emplace_back(id, logits[id]);
        }
        require(!winners.empty(), "No valid continuation");
        std::fill(logits.begin(), logits.end(), -std::numeric_limits<float>::max());
        for (auto [id, x] : winners)
            logits[id] = x;
    }
};
} // namespace
void constrain_json(Job &job, const Tokenizer &tok, Json schema, bool thinking) {
    validate(schema);
    require(schema.value("type", "") == "object" || schema.value("type", "") == "array",
            "Expected an object or array");
    auto g = std::make_shared<Grammar>(Grammar{tok, std::move(schema), {}, thinking});
    int k = job.sampling.temperature == 0 ? 1 : job.sampling.top_k;
    require(k > 0 && k <= 128, "Schema top-k limit");
    job.constrain = [g, k](auto &v, int) {
        if (!g->thinking)
            g->mask(v, k);
    };
    job.advance = [g](int token) {
        if (g->thinking) {
            g->thinking = token != think_close;
            return false;
        }
        g->text += g->tok.decode(token);
        return g->check() == 2;
    };
}
} // namespace cordite
