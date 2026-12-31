"""Print a repeatable offline API compatibility snapshot using check_protocol."""
import argparse
import json
import subprocess


def cases():
    messages, chat, responses, legacy = "messages", "chat/completions", "responses", "completions"
    user = {"role": "user", "content": "sample"}
    reminder = {"role": "system", "content": "answer briefly"}
    function = {"name": "fixture", "description": "Test",
                "parameters": {"type": "object", "properties": {}}}
    call = "<tool_call>\n<function=fixture>\n</function>\n</tool_call>"
    search = ("<tool_call>\n<function=web_search>\n<parameter=query>\nexample\n"
              "</parameter>\n</function>\n</tool_call>")
    base = {messages: {"messages": [user]}, chat: {"messages": [user]},
            responses: {"input": "sample"}, legacy: {"prompt": "sample"}}

    def case(route, name, fields, reply="hello"):
        limit = "max_output_tokens" if route == responses else "max_tokens"
        body = {"model": "fixture", limit: 128, "temperature": 0, **base.get(route, {}), **fields}
        return name, {"route": route, "body": body, "reply": reply}

    for label, history in [
        ("final system", [user, reminder]),
        ("system only", [reminder]),
        ("empty", []),
        ("prefix", [user, {"role": "assistant", "content": "go"}]),
        ("empty user", [{"role": "user", "content": []}]),
        ("document", [{"role": "user", "content": [{"type": "document"}]}]),
        ("redacted", [user, {"role": "assistant", "content": [
            {"type": "redacted_thinking", "data": "synthetic"}]}, user]),
    ]:
        yield case(messages, label, {"messages": history})
    for key, value in [
        ("output_config", {"format": {"type": "json_schema", "schema": {"type": "object"}}}),
        ("context_management", {"edits": []}), ("container", "fixture"),
        ("metadata", {"user_id": "example"}), ("cache_control", {"type": "ephemeral"}),
        ("output_config", {"effort": "low"}), ("service_tier", "auto"),
    ]:
        yield case(messages, f"{key}={value}", {key: value})
    yield case(messages, "omit thinking", {"thinking": {"type": "adaptive", "display": "omitted"}},
               "example</think>answer")
    yield case(messages, "tiny budget", {"thinking": {"type": "enabled", "budget_tokens": 1}},
               "a few words</think>answer")
    for route, tool, choice in [
        (messages, {"name": "fixture", "input_schema": function["parameters"]},
         {"type": "tool", "name": "fixture"}),
        (chat, {"type": "function", "function": function}, "required"),
        (responses, {"type": "function", **function}, "required"),
    ]:
        yield case(route, "force client", {"tools": [tool], "tool_choice": choice})
        options = ({"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}
                   if route == messages else {"parallel_tool_calls": False})
        yield case(route, "single call", {"tools": [tool], **options}, call + call)
    for route, kinds in [
        (messages, ["web_search_20250305", "web_search_20260209", "web_search_20260318",
                    "tool_search_tool_regex_20251119", "web_fetch_20250910"]),
        (responses, ["web_search", "file_search", "computer_use_preview", "mcp"]),
    ]:
        for kind in kinds:
            tool = {"type": kind, "name": "web_search"} if route == messages else {"type": kind}
            yield case(route, kind, {"tools": [tool]}, search)
    for key, value in [
        ("logprobs", False), ("n", 2), ("reasoning_effort", "minimal"),
        ("reasoning_effort", "medium"), ("functions", [function]), ("web_search_options", {}),
        ("store", True), ("modalities", ["audio"]), ("stream_options", {"include_usage": False}),
        ("stream_options", None),
    ]:
        yield case(chat, f"{key}={value}", {"stream": True, key: value})
    for key, value in [
        ("previous_response_id", "resp_example"), ("conversation", "conv_example"),
        ("background", True), ("truncation", "auto"), ("include", ["web_search_call.action.sources"]),
        ("metadata", {"foo": "test"}), ("reasoning", {"effort": "minimal"}),
        ("input", [{"type": "item_reference", "id": "example"}]),
        ("input", [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "test"}]}, user]),
    ]:
        yield case(responses, f"{key}={value}", {key: value})
    for key, value in [("echo", True), ("best_of", 2), ("prompt", ["test", "more"]),
                       ("suffix", "tail"), ("n", 2)]:
        yield case(legacy, key, {key: value})
    for route in ["responses/input_tokens", "responses/compact", "messages/batches"]:
        yield case(route, "route", {})


def describe(route, observation):
    if "error" in observation:
        return observation["error"]
    response = observation["result"]
    if response is None:
        return "no route"
    lookups = observation["lookups"]
    if route == "messages":
        blocks = [block["type"] for block in response["content"]]
        text = "".join(block.get("text", "") for block in response["content"])
        thinking_chars = sum(len(block.get("thinking", "")) for block in response["content"])
        return (f"{blocks} {response['stop_reason']} lookups={lookups} "
                f"thinking_chars={thinking_chars} text={text!r}")
    if route == "chat/completions":
        first = response["choices"][0]
        calls = len(first["message"].get("tool_calls", []))
        usage = sum(event.get("choices") == [] for event in observation["events"])
        return f"calls={calls} {first['finish_reason']} usage_chunks={usage}"
    if route == "responses":
        items = [item["type"] for item in response["output"]]
        return f"{items} {response['status']} lookups={lookups} fields={','.join(sorted(response))}"
    if route == "completions":
        return f"choices={len(response['choices'])} text={response['choices'][0]['text']!r}"
    return f"fields={sorted(response)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check_protocol")
    parser.add_argument("config", help="TOML file specifying the checkpoint for its tokenizer")
    args = parser.parse_args()
    probes = list(cases())
    data = "".join(json.dumps(task) + "\n" for _, task in probes)
    result = subprocess.run([args.check_protocol, args.config, "--audit"], check=True, text=True,
                            input=data, stdout=subprocess.PIPE, timeout=120)
    rows = zip(probes, result.stdout.splitlines(), strict=True)
    for index, ((label, task), line) in enumerate(rows, 1):
        route = task["route"]
        print(index, route, label, "=>", describe(route, json.loads(line)))


if __name__ == "__main__":
    main()
