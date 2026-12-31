#include "tools.hpp"
#include "scheduler.hpp"
#include <algorithm>
#include <string_view>
#include <valijson/adapters/nlohmann_json_adapter.hpp>
#include <valijson/schema_parser.hpp>
#include <valijson/validator.hpp>
namespace cordite {
namespace {
void check_tool(bool valid, ToolError::Kind kind) {
    if (!valid)
        throw ToolError(kind);
}
// Enforce the provider's strict dialect before compiling. Never allow remote
// references, arbitrary regexes or keywords the validator would silently ignore.
bool schema_supported(const Json &s, bool messages, int depth) {
    if (depth >= 16 || !s.is_object() || !s.contains("type"))
        return false;
    auto type = s.at("type");
    if (type.is_array() && type.size() == 2 && (type[0] == "null" || type[1] == "null"))
        type = Json(type[type[0] == "null" ? 1 : 0]);
    for (auto &[key, v] : s.items()) {
        if (key == "type" || key == "title" || key == "description" || key == "const")
            continue;
        if (key == "enum" && v.is_array() && !v.empty())
            continue;
        if (type == "object" &&
            (key == "properties" || key == "required" || key == "additionalProperties"))
            continue;
        if (type == "array" && key == "items")
            continue;
        if (v.is_number_integer() && v >= 0 &&
            ((type == "array" && (key == "minItems" || key == "maxItems")) ||
             (type == "string" && (key == "minLength" || key == "maxLength"))))
            continue;
        if ((type == "number" || type == "integer") && v.is_number() &&
            (key == "minimum" || key == "maximum"))
            continue;
        return false;
    }
    if (type == "object") {
        if (!s.contains("additionalProperties") || s.at("additionalProperties") != false)
            return false;
        const Json empty = Json::object();
        const auto &props = s.contains("properties") ? s.at("properties") : empty;
        if (!props.is_object())
            return false;
        std::set<std::string> keys;
        if (s.contains("required")) {
            if (!s.at("required").is_array())
                return false;
            for (auto &key : s.at("required"))
                if (!key.is_string() || !props.contains(key.get<std::string>()) ||
                    !keys.insert(key.get<std::string>()).second)
                    return false;
        }
        for (auto &[key, prop] : props.items())
            if ((!messages && !keys.contains(key)) || !schema_supported(prop, messages, depth + 1))
                return false;
        return true;
    }
    if (type == "array")
        return s.contains("items") && schema_supported(s.at("items"), messages, depth + 1);
    return type == "string" || type == "number" || type == "integer" || type == "boolean" ||
           type == "null";
}
// Some clients describe optional arguments with a nullable type list or
// anyOf. Keep a plain string verbatim, including numeric-looking queries.
nlohmann::ordered_json argument(const Json &prop, const std::string &value) {
    const Json *type = nullptr;
    bool nullable = false;
    if (prop.contains("type")) {
        auto &t = prop.at("type");
        if (t.is_array() && t.size() == 2 && (t[0] == "null" || t[1] == "null")) {
            type = &t[t[0] == "null" ? 1 : 0];
            nullable = true;
        } else
            type = &t;
    } else if (prop.contains("anyOf")) {
        auto &options = prop.at("anyOf");
        if (options.is_array() && options.size() == 2 &&
            options[0].contains("type") && options[1].contains("type") &&
            (options[0]["type"] == "null" || options[1]["type"] == "null")) {
            type = &options[options[0]["type"] == "null" ? 1 : 0]["type"];
            nullable = true;
        }
    }
    if (nullable && value == "null")
        return nullptr;
    if (!type || *type == "string")
        return value;
    auto parsed = nlohmann::ordered_json::parse(value, nullptr, false);
    if (parsed.is_discarded())
        return value;
    return parsed;
}
} // namespace
namespace {
using Ids = std::vector<int>;
// Qwen's vocabulary includes merged pieces such as {" and [". Keep every
// token with the requested first non-whitespace byte, including such merges.
struct JsonOpeners {
    Ids object, array;
    explicit JsonOpeners(const Tokenizer &tok) {
        for (int id = 0; id < eos; ++id) {
            auto text = tok.decode(id);
            auto start = text.find_first_not_of(" \t\r\n");
            if (start == text.npos || text[start] == '{')
                object.push_back(id);
            if (start == text.npos || text[start] == '[')
                array.push_back(id);
        }
    }
};
struct ToolSyntax {
    struct Parameter {
        Ids tag;
        bool required;
        const Ids *opening;
        bool string;
    };
    struct Function {
        Ids tag;
        std::vector<Parameter> parameters;
        bool open = false;
    };
    const Tokenizer &tok;
    ChatOutput channel;
    std::vector<Function> functions;
    const Ids close = tok.encode("</function>\n");
    const Ids newline = tok.encode("\n");
    const Ids blank_line = tok.encode("\n\n");
    const bool mixed;
    enum State { outside, function, parameter, value, separator, end, untyped } state = outside;
    std::vector<bool> used;
    std::vector<int> choices;
    size_t offset = 0;
    int selected = -1;
    const Ids *opening = nullptr;
    std::string tail;

    ToolSyntax(const Tokenizer &tok, const Json &tools, const std::set<std::string> &guided, bool thinking)
        : tok(tok), channel(thinking), mixed(guided.size() != tools.size()) {
        for (const auto &tool : tools) {
            auto &fn = tool.at("function");
            if (!guided.contains(fn.at("name").get_ref<const std::string &>()))
                continue;
            Function f;
            f.tag = tok.encode("\n<function=" + fn.at("name").get<std::string>() + ">\n");
            auto schema = fn.value("parameters", Json::object());
            auto props = schema.value("properties", Json::object());
            auto required = schema.value("required", Json::array());
            // Schemas without a property list may allow arbitrary keys.
            f.open = props.empty() && (!schema.contains("additionalProperties") ||
                                       schema.at("additionalProperties") != false);
            for (auto &[key, prop] : props.items()) {
                require(valid_tool_name(key), "Unsupported parameter name");
                const Ids *first = nullptr;
                if (prop.contains("type") && (prop["type"] == "object" || prop["type"] == "array")) {
                    // A worker uses a single checkpoint vocabulary. Build the
                    // index once on the request thread, outside the decode loop.
                    static const JsonOpeners openers(tok);
                    first = prop["type"] == "object" ? &openers.object : &openers.array;
                }
                const auto &type = prop.at("type");
                bool string = type == "string" ||
                              (type.is_array() && std::find(type.begin(), type.end(), "string") != type.end());
                f.parameters.push_back({tok.encode("<parameter=" + key + ">\n"),
                                        std::find(required.begin(), required.end(), key) != required.end(),
                                        first, string});
            }
            functions.push_back(std::move(f));
        }
    }
    const Ids &path(int choice) const {
        if (state == function)
            return functions[choice].tag;
        return choice < 0 ? close : functions[selected].parameters[choice].tag;
    }
    // An empty string can have both framing newlines in a single BPE token.
    bool allows_blank_line(int i) const {
        return state == parameter && i >= 0 && functions[selected].parameters[i].string &&
               newline.size() == 1 && blank_line.size() == 1 && offset + 1 == path(i).size() &&
               path(i).back() == newline.front();
    }
    Ids next() const {
        // In a mixed list, observe the model's choice without biasing its name.
        if (mixed && state == function)
            return {};
        Ids tokens;
        for (int i : choices) {
            tokens.push_back(path(i).at(offset));
            if (allows_blank_line(i))
                tokens.push_back(blank_line.front());
        }
        std::sort(tokens.begin(), tokens.end());
        tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
        return tokens;
    }
    Ids parameters() {
        state = parameter;
        offset = 0;
        choices.clear();
        bool complete = true;
        for (size_t i = 0; i < used.size(); ++i)
            if (!used[i]) {
                choices.push_back(i);
                complete &= !functions[selected].parameters[i].required;
            }
        if (complete)
            choices.push_back(-1);
        return next();
    }
    Ids step(int token) {
        auto part = channel.push(token);
        if (state == outside) {
            if (part != ChatOutput::Channel::answer || token != call_start)
                return {};
            state = function;
            choices.clear();
            offset = 0;
            for (size_t i = 0; i < functions.size(); ++i)
                choices.push_back(i);
            return next();
        }
        if (token == call_end) {
            state = outside;
            return {};
        }
        if (state == untyped)
            return {};
        if (state == value) {
            // Values are free text. Keep only enough bytes to recognize a
            // closing tag split across arbitrary token boundaries.
            tail += tok.decode(token);
            if (opening) {
                if (tail.find_first_not_of(" \t\r\n") == tail.npos) {
                    tail.clear();
                    return *opening;
                }
                opening = nullptr;
            }
            if (tail.ends_with("</parameter>\n"))
                return parameters();
            if (tail.ends_with("</parameter>")) {
                state = separator;
                return newline;
            }
            if (tail.size() > 12)
                tail.erase(0, tail.size() - 12);
            return {};
        }
        if (state == separator)
            return parameters();
        std::erase_if(choices, [&](int i) {
            return path(i).at(offset) != token && !(allows_blank_line(i) && token == blank_line.front());
        });
        if (choices.empty() && mixed && state == function) {
            state = untyped;
            return {};
        }
        require(!choices.empty(), "Invalid tool continuation");
        int choice = choices.front();
        if (++offset != path(choice).size())
            return next();
        if (state == function) {
            selected = choice;
            auto &f = functions[selected];
            if (f.open) {
                state = untyped;
                return {};
            }
            used.assign(f.parameters.size(), false);
            return parameters();
        }
        if (choice < 0) {
            state = end;
            return {call_end};
        }
        used[choice] = true;
        tail.clear();
        state = value;
        opening = functions[selected].parameters[choice].opening;
        return opening ? *opening : Ids{};
    }
};
} // namespace
void constrain_tools(Job &job, const Tokenizer &tok, const Json &tools,
                     const std::set<std::string> &guided, bool thinking) {
    auto syntax = std::make_shared<ToolSyntax>(tok, tools, guided, thinking);
    job.tool_step = [syntax](int id) { return syntax->step(id); };
}
ToolValidator compile_tool_schema(const Json &schema, bool messages) {
    using Adapter = valijson::adapters::NlohmannJsonAdapter;
    check_tool(schema.contains("type") && schema.at("type") == "object" &&
                   schema_supported(schema, messages, 0),
               ToolError::schema);
    auto compiled = std::make_shared<valijson::Schema>();
    try {
        valijson::SchemaParser{}.populateSchema(Adapter(schema), *compiled);
    } catch (const std::exception &) {
        throw ToolError(ToolError::schema);
    }
    return [compiled](const Json &args) {
        valijson::ValidationResults errors;
        if (valijson::Validator{}.validate(*compiled, Adapter(args), &errors))
            return;
        // Keep library diagnostics (which may contain argument data) private.
        for (const auto &error : errors)
            if (error.description.starts_with("Missing required property"))
                throw ToolError(ToolError::missing);
        throw ToolError(ToolError::type);
    };
}
// Match the checkpoint's json.dumps(..., ensure_ascii=False) separators.
std::string tool_json(const nlohmann::ordered_json &value) {
    auto text = value.dump();
    std::string out;
    out.reserve(text.size());
    bool quoted = false;
    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        out += c;
        if (quoted && c == '\\')
            out += text.at(++i);
        else if (c == '"')
            quoted = !quoted;
        else if (!quoted && (c == ',' || c == ':'))
            out += ' ';
    }
    return out;
}
std::string tool_body(const Json &call) try {
    auto &fn = call.at("function");
    auto name = fn.at("name").get<std::string>();
    check_tool(valid_tool_name(name), ToolError::history);
    nlohmann::ordered_json args = fn.at("arguments");
    if (args.is_string())
        args = nlohmann::ordered_json::parse(args.get_ref<const std::string &>(), nullptr, false);
    check_tool(args.is_object(), ToolError::history);
    std::string body = "<function=" + name + ">\n";
    for (auto &[key, v] : args.items()) {
        check_tool(valid_tool_name(key), ToolError::history);
        body += "<parameter=" + key + ">\n" + (v.is_string() ? v.get<std::string>() : tool_json(v)) +
                "\n</parameter>\n";
    }
    return body + "</function>\n";
} catch (const Json::exception &) {
    throw ToolError(ToolError::history);
}
bool ToolParser::push(int id, const std::string &text) {
    if (!active) {
        if (id != call_start)
            return false;
        active = true;
        buffer.clear();
        name.clear();
        schema = nullptr;
        args = nlohmann::ordered_json::object();
        return true;
    }
    if (id == call_end) {
        constexpr std::string_view close = "</function>";
        auto pos = buffer.find_first_not_of(" \r\n\t");
        auto consume_close = [&] {
            check_tool(pos != buffer.npos && buffer.compare(pos, close.size(), close) == 0,
                       ToolError::malformed);
            pos = buffer.find_first_not_of(" \r\n\t", pos + close.size());
        };
        check_tool(!name.empty(), ToolError::malformed);
        consume_close();
        // Only best-effort client calls may repeat the final tag once.
        // Strict functions and built-in search both have validators.
        auto it = validators.find(name);
        if (it == validators.end() && pos != buffer.npos)
            consume_close();
        check_tool(pos == buffer.npos, ToolError::malformed);
        if (it != validators.end())
            it->second(Json(args));
        calls.push_back(
            {{"type", "function"}, {"function", {{"name", name}, {"arguments", args.dump()}}}});
        active = false;
        return true;
    }
    check_tool(id < eos, ToolError::malformed);
    buffer += text;
    if (name.empty()) {
        auto start = buffer.find("<function=");
        if (start == buffer.npos)
            return true;
        auto end = buffer.find('>', start);
        if (end == buffer.npos)
            return true;
        check_tool(buffer.find_first_not_of(" \r\n\t") == start, ToolError::malformed);
        name = buffer.substr(start + 10, end - start - 10);
        check_tool(valid_tool_name(name), ToolError::malformed);
        bool known = false;
        for (auto &t : tools) {
            auto &fn = t.at("function");
            if (fn.at("name") == name) {
                known = true;
                if (fn.contains("parameters"))
                    schema = &fn.at("parameters");
                break;
            }
        }
        check_tool(known, ToolError::unknown);
        buffer.erase(0, end + 1);
    }
    for (;;) {
        auto start = buffer.find("<parameter=");
        if (start == buffer.npos)
            break;
        auto end = buffer.find('>', start);
        if (end == buffer.npos)
            break;
        auto close = buffer.find("</parameter>", end);
        if (close == buffer.npos)
            break;
        check_tool(buffer.find_first_not_of(" \r\n\t") == start, ToolError::malformed);
        auto key = buffer.substr(start + 11, end - start - 11);
        check_tool(valid_tool_name(key), ToolError::malformed);
        check_tool(!args.contains(key), ToolError::duplicate);
        auto value = buffer.substr(end + 1, close - end - 1);
        if (value.starts_with('\n'))
            value.erase(0, 1);
        if (value.ends_with('\n'))
            value.pop_back();
        nlohmann::ordered_json parsed = value;
        if (schema && schema->contains("properties") && schema->at("properties").contains(key))
            parsed = argument(schema->at("properties").at(key), value);
        args[key] = parsed;
        buffer.erase(0, close + 12);
    }
    return true;
}
} // namespace cordite
