"""Exercise all three API adapters offline with a scripted model and mock search."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


USER = {"role": "user", "content": "Look up example."}
REMINDER = {"role": "system", "content": [{"type": "text", "text": "Be brief."}]}
SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}},
          "required": ["query"], "additionalProperties": False}
ARGS = {"query": "example"}
FUNCTION = {"name": "web_search", "parameters": SCHEMA}
CHAT_TOOL = {"type": "function", "function": FUNCTION}
RESPONSE_TOOL = {"type": "function", **FUNCTION}
MESSAGE_TOOL = {"name": "web_search", "input_schema": SCHEMA}
SERVER_TOOL = {"name": "web_search", "type": "web_search_20250305", "max_uses": 8}
CALL = ("<tool_call>\n<function=web_search>\n<parameter=query>\nexample\n"
        "</parameter>\n</function>\n</tool_call>")
FORMAT = {"name": "fixture", "strict": True, "schema": SCHEMA}
JSON_REPLY = '{"query":"example"}'
CHAT, RESPONSES, MESSAGES = "chat/completions", "responses", "messages"
TEXT = "hello🐈"


def byte_tokenizer(directory):
    """Build a disposable byte vocabulary so CPU CI needs no model files."""
    controls = {248044: "<|endoftext|>", 248045: "<|im_start|>", 248046: "<|im_end|>",
                248058: "<tool_call>", 248059: "</tool_call>", 248068: "<think>", 248069: "</think>"}
    with (directory / "tiktoken.model").open("wb") as vocab:
        for rank in range(min(controls)):
            # Unused ranks must be unique and never merge ordinary byte pairs.
            piece = bytes([rank]) if rank < 256 else f"unused_{rank}_".encode()
            vocab.write(base64.b64encode(piece) + b" %d\n" % rank)
    decoder = {key: {"content": value} for key, value in controls.items()}
    (directory / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": decoder}))
    config = directory / "fixture.toml"
    config.write_text("model = " + json.dumps(str(directory)) + "\n")
    return config


class Protocol(unittest.TestCase):
    def send(self, route, reply=TEXT, *, lookups=0, error=None, **options):
        body = {"model": "fixture", "temperature": 0}
        if route == RESPONSES:
            body.update(input=[USER], max_output_tokens=256)
        else:
            body["messages"] = [USER]
            if route == CHAT:
                body["max_completion_tokens"] = 256
            elif route == MESSAGES:
                body["max_tokens"] = 256
        body.update(options)
        task = {"route": route, "body": body, "reply": reply}
        self.worker.stdin.write(json.dumps(task) + "\n")
        self.worker.stdin.flush()
        line = self.worker.stdout.readline()
        self.assertTrue(line, "Protocol driver exited without a response")
        record = json.loads(line)
        self.assertEqual(record["lookups"], lookups)
        self.assertEqual(record.get("error"), error)
        stream = not error and options.get("stream", False)
        self.assertEqual(record["done"], int(stream and route == CHAT))
        self.assertEqual(bool(record["events"]), bool(stream))
        if error:
            return
        result = record["result"]
        if not route.endswith("/count_tokens"):
            self.assertTrue(result["id"])
            self.assertEqual(result["model"], "fixture")
            usage = result["usage"]
            inputs, outputs = (("prompt_tokens", "completion_tokens") if route == CHAT
                               else ("input_tokens", "output_tokens"))
            self.assertGreater(usage[inputs], 0)
            self.assertGreater(usage[outputs], 0)
            if route != MESSAGES:
                self.assertEqual(usage["total_tokens"], usage[inputs] + usage[outputs])
        return result, record["events"]


class ChatCompletions(Protocol):
    def test_redundant_function_close(self):
        tool = {"type": "function", "function": {"name": "client_ping"}}
        start = "Checking. <tool_call>\n<function=client_ping>\n"
        end = "</function>\n</tool_call>"
        reply = start + "</function>\n" + end
        for stream in (False, True):
            result, events = self.send(CHAT, reply, tools=[tool], stream=stream)
            choice, = result["choices"]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertEqual(choice["message"]["content"], "Checking. ")
            call, = choice["message"]["tool_calls"]
            self.assertEqual(call["function"], {"name": "client_ping", "arguments": "{}"})
            if stream:
                deltas = [c["delta"] for e in events for c in e["choices"]]
                self.assertEqual("".join(d.get("content", "") for d in deltas), "Checking. ")
                sent, = [c for d in deltas for c in d.get("tool_calls", [])]
                self.assertEqual(sent["function"], call["function"])
                self.assertEqual(sent["id"], call["id"])

        for bad in (start + "</function>\n</function>\n" + end,
                    start + "</function>\nextra\n" + end,
                    start + "</function>\n</function>\n"):
            result, events = self.send(CHAT, bad, tools=[tool], stream=True)
            message = result["choices"][0]["message"]
            self.assertEqual(message["content"], bad)
            self.assertNotIn("tool_calls", message)
            self.assertFalse(any("tool_calls" in c["delta"] for e in events for c in e["choices"]))

    def test_long_tool_names(self):
        name = "x" * 256
        key = "field_" + "é" * 150
        schema = {"type": "object", "properties": {key: {"type": "string"}},
                  "required": [key], "additionalProperties": False}
        reply = CALL.replace("web_search", name).replace("query", key)
        for strict in (False, True):
            with self.subTest(strict=strict):
                tool = {"type": "function", "function": {
                    "name": name, "parameters": schema, "strict": strict}}
                result, events = self.send(CHAT, reply, tools=[tool], stream=True,
                                           max_completion_tokens=1024)
                message = result["choices"][0]["message"]
                call, = message["tool_calls"]
                self.assertEqual(call["function"]["name"], name)
                self.assertEqual(json.loads(call["function"]["arguments"]), {key: "example"})
                delta, = [c for e in events for choice in e["choices"]
                          for c in choice["delta"].get("tool_calls", [])]
                self.assertEqual(delta["function"], call["function"])
                history = [USER, message, {"role": "tool", "tool_call_id": call["id"], "content": "ok"}]
                self.send(CHAT, messages=history, tools=[tool])
        for invalid in ("", name + ">", name + "<", name + "\n", name + "\r"):
            self.send(CHAT, tools=[{"type": "function", "function": {"name": invalid}}],
                      error="request_tool_name")

    def test_large_tool_list(self):
        tools = [{"type": "function", "function": {"name": f"lookup_{i}"}} for i in range(1023)]
        tools.append(CHAT_TOOL)
        answer, _ = self.send(CHAT, CALL, tools=tools)
        call, = answer["choices"][0]["message"]["tool_calls"]
        self.assertEqual(call["function"]["name"], "web_search")
        self.assertEqual(json.loads(call["function"]["arguments"]), ARGS)
        self.send(CHAT, tools=tools + [tools[0]], error="request_tool_name")
        self.send(CHAT, tools=CHAT_TOOL, error="request_tools")

    def test_developer_and_tool_history(self):
        history = [{"role": "developer", "content": [{"type": "text", "text": "Be brief."}]}, USER,
                   {"role": "assistant", "content": None, "tool_calls": [
                       {"id": "abc", "type": "function", "function": {
                           "name": "web_search", "arguments": JSON_REPLY}}]},
                   {"role": "tool", "tool_call_id": "abc", "content": "Example"}]
        result, _ = self.send(CHAT, messages=history)
        self.assertEqual(result["object"], "chat.completion")
        choice, = result["choices"]
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertEqual(choice["message"]["content"], TEXT)
        self.assertEqual(choice["finish_reason"], "stop")

    def test_usage_and_stream_order(self):
        for usage in (True, False):
            with self.subTest(usage=usage):
                answer, events = self.send(CHAT, TEXT + "<END>discard", stop=["<END>"],
                                           stream=True, stream_options={"include_usage": usage})
                for event in events:
                    self.assertEqual(event["object"], "chat.completion.chunk")
                    for field in ("id", "created", "model"):
                        self.assertEqual(event[field], answer[field])
                if usage:
                    final = events.pop()
                    self.assertEqual(final["choices"], [])
                    self.assertEqual(final["usage"], answer["usage"])
                choices = [event["choices"][0] for event in events]
                self.assertTrue(all(event.get("usage") is None for event in events))
                self.assertTrue(all(c["index"] == 0 for c in choices))
                self.assertEqual(choices[0]["delta"]["role"], "assistant")
                self.assertTrue(all(c["finish_reason"] is None for c in choices[:-1]))
                self.assertEqual(choices[-1]["finish_reason"], "stop")
                self.assertEqual(choices[-1]["delta"], {})
                self.assertEqual("".join(c["delta"].get("content", "") for c in choices), TEXT)

    def test_parallel_client_calls(self):
        answer, events = self.send(CHAT, CALL * 2, tools=[CHAT_TOOL], stream=True,
                                   parallel_tool_calls=True, stream_options={"include_usage": False})
        calls = answer["choices"][0]["message"]["tool_calls"]
        self.assertEqual(len({call["id"] for call in calls}), 2)
        deltas = [call for e in events for call in e["choices"][0]["delta"].get("tool_calls", [])]
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")
        for index, call in enumerate(calls):
            parts = [d for d in deltas if d["index"] == index]
            self.assertEqual(parts[0]["id"], call["id"])
            self.assertEqual(parts[0]["function"]["name"], "web_search")
            arguments = "".join(p["function"].get("arguments", "") for p in parts)
            self.assertEqual(arguments, call["function"]["arguments"])
            self.assertEqual(json.loads(arguments), ARGS)

    def test_thinking_uses_budget(self):
        result, events = self.send(CHAT, "one two three</think>answer", max_completion_tokens=1,
                                   reasoning_effort="high", stream=True, stream_options={"include_usage": True})
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        self.assertFalse(choice["message"]["content"])
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 1)
        self.assertEqual(events[-1]["usage"]["completion_tokens_details"]["reasoning_tokens"], 1)

    def test_followup_reasoning_channels(self):
        history = [USER, {"role": "assistant", "reasoning": "history", "content": "Example."},
                   {"role": "user", "content": "And the next one?"}]
        for thought in ("", " ", "new🐈"):
            for stream in (False, True):
                with self.subTest(thought=thought, stream=stream):
                    result, events = self.send(CHAT, thought + "</think>answer", messages=history,
                                               reasoning_effort="xhigh", stream=stream, tools=[CHAT_TOOL])
                    msg = result["choices"][0]["message"]
                    self.assertEqual(msg["content"], "answer")
                    self.assertEqual(msg.get("reasoning_content", ""), thought)
                    self.assertEqual("reasoning_content" in msg, bool(thought))
                    usage = result["usage"]
                    self.assertEqual(usage["completion_tokens_details"]["reasoning_tokens"] > 0, bool(thought))
                    if stream:
                        self.assertEqual(events[-1]["usage"], usage)
                        deltas = [c["delta"] for event in events for c in event["choices"]]
                        for key in ("reasoning_content", "content"):
                            self.assertEqual("".join(d.get(key, "") for d in deltas), msg.get(key, ""))

    def test_json_schema(self):
        result, _ = self.send(CHAT, JSON_REPLY, response_format={"type": "json_schema", "json_schema": FORMAT})
        self.assertEqual(json.loads(result["choices"][0]["message"]["content"]), ARGS)

    def test_unsupported_options(self):
        self.send(CHAT, n=2, error="request_sampling")
        self.send(CHAT, web_search_options={}, error="tool_search_unsupported")
        self.send(CHAT, tools=[CHAT_TOOL], tool_choice="required", error="tool_choice_unsupported")

    def test_chat_single_call_stream(self):
        result, events = self.send(CHAT, CALL * 2, stream=True, tools=[CHAT_TOOL],
                                   parallel_tool_calls=False, stream_options={"include_usage": False})
        call, = result["choices"][0]["message"]["tool_calls"]
        delta, = [c for event in events for c in event["choices"][0]["delta"].get("tool_calls", [])]
        self.assertEqual(delta["id"], call["id"])
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertFalse(any("usage" in event for event in events))


class Responses(Protocol):
    def test_large_tool_list(self):
        tools = [{"type": "function", "name": f"lookup_{i}"} for i in range(1023)]
        tools.append(RESPONSE_TOOL)
        result, _ = self.send(RESPONSES, CALL, tools=tools)
        self.assertEqual(result["tools"], tools)
        call, = result["output"]
        self.assertEqual(call["name"], "web_search")
        self.assertEqual(json.loads(call["arguments"]), ARGS)

    def streamed(self, reply, **options):
        answer, events = self.send(RESPONSES, reply, stream=True, **options)
        self.assertEqual(answer["object"], "response")
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertEqual([e["type"] for e in events[:2]], ["response.created", "response.in_progress"])
        for event in events[:2]:
            self.assertEqual(event["response"]["id"], answer["id"])
            self.assertEqual(event["response"]["status"], "in_progress")
        self.assertEqual(events[-1]["type"], "response." + answer["status"])
        self.assertEqual(events[-1]["response"], answer)
        return answer, events[2:-1]

    def test_text_stream(self):
        result, events = self.streamed(TEXT, instructions="Use the supplied data.")
        item, = result["output"]
        self.assertEqual(result["status"], "completed")
        self.assertEqual((item["type"], item["role"]), ("message", "assistant"))
        self.assertEqual(events[0]["item"]["id"], item["id"])
        self.assertEqual(events[-1]["item"], item)
        self.assertEqual([e["type"] for e in events[:2]], [
            "response.output_item.added", "response.content_part.added"])
        self.assertEqual([e["type"] for e in events[-3:]], [
            "response.output_text.done", "response.content_part.done", "response.output_item.done"])
        self.assertTrue(all(e["output_index"] == 0 for e in events))
        for event in events[1:-1]:
            self.assertEqual((event["item_id"], event["content_index"]), (item["id"], 0))
        self.assertTrue(all(e["type"] == "response.output_text.delta" for e in events[2:-3]))
        self.assertEqual("".join(e["delta"] for e in events[2:-3]), TEXT)
        self.assertEqual(events[-3]["text"], TEXT)
        self.assertEqual(events[-2]["part"], item["content"][0])
        self.assertEqual(item["content"][0]["text"], TEXT)

    def test_function_call_and_replay(self):
        result, events = self.streamed(CALL, tools=[RESPONSE_TOOL])
        item, = result["output"]
        self.assertEqual((item["type"], item["name"]), ("function_call", "web_search"))
        self.assertTrue(item["call_id"])
        self.assertNotEqual(item["call_id"], item["id"])
        self.assertEqual(events[-1]["item"], item)
        self.assertEqual(events[-2]["type"], "response.function_call_arguments.done")
        parts = [e for e in events if e["type"] == "response.function_call_arguments.delta"]
        self.assertTrue(all(e["item_id"] == item["id"] and e["output_index"] == 0 for e in parts))
        self.assertEqual("".join(e["delta"] for e in parts), item["arguments"])
        self.assertEqual(events[-2]["arguments"], item["arguments"])
        self.assertEqual(json.loads(item["arguments"]), ARGS)
        output = {"type": "function_call_output", "call_id": item["call_id"], "output": "Example"}
        follow, _ = self.send(RESPONSES, input=[USER, item, output], tools=[RESPONSE_TOOL])
        self.assertEqual(follow["output"][0]["content"][0]["text"], TEXT)

    def test_incomplete(self):
        result, _ = self.streamed(" word" * 24, max_output_tokens=16)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["incomplete_details"]["reason"], "max_output_tokens")
        self.assertEqual(result["usage"]["output_tokens"], 16)

    def test_structured_output(self):
        text = {"format": {"type": "json_schema", **FORMAT}}
        result, _ = self.send(RESPONSES, JSON_REPLY, text=text, reasoning={"effort": "none"})
        self.assertEqual(json.loads(result["output"][0]["content"][0]["text"]), ARGS)
        self.send(RESPONSES, text=text, tools=[RESPONSE_TOOL], error="request_format")

    def test_state_references(self):
        self.send(RESPONSES, previous_response_id="resp_fixture", error="request_history")
        self.send(RESPONSES, input=[{"type": "item_reference", "id": "msg_fixture"}],
                  error="request_history")

    def test_builtin_search(self):
        result, _ = self.streamed(CALL, tools=[{"type": "web_search"}], max_tool_calls=1, lookups=1)
        self.assertEqual(result["output"][-1]["content"][0]["text"], "synthetic answer")
        self.send(RESPONSES, tools=[{"type": "web_search", "external_web_access": False}],
                  error="tool_search_unsupported")

    def test_responses_single_call_stream(self):
        result, events = self.streamed(CALL * 2, tools=[RESPONSE_TOOL], parallel_tool_calls=False)
        item, = result["output"]
        self.assertEqual(item["type"], "function_call")
        self.assertFalse(result["parallel_tool_calls"])
        self.assertEqual(result["tools"], [RESPONSE_TOOL])
        self.assertEqual(result["tool_choice"], "auto")
        self.assertEqual([e["item"]["id"] for e in events if e["type"] == "response.output_item.added"],
                         [item["id"]])

    def test_responses_search_sources_and_replay(self):
        result, events = self.streamed(CALL, tools=[{"type": "web_search"}], lookups=1,
                                       include=["web_search_call.action.sources"])
        search, answer = result["output"]
        self.assertEqual((search["type"], search["status"]), ("web_search_call", "completed"))
        self.assertEqual(search["action"], {"type": "search", "query": ARGS["query"],
                                            "sources": [{"type": "url", "url": "https://example.org/"}]})
        self.assertEqual([e["type"] for e in events[:5]], [
            "response.output_item.added", "response.web_search_call.in_progress",
            "response.web_search_call.searching", "response.web_search_call.completed",
            "response.output_item.done"])
        self.assertEqual(events[0]["item"]["id"], search["id"])
        self.assertTrue(all(e["item_id"] == search["id"] for e in events[1:4]))
        self.assertEqual(events[4]["item"], search)
        self.assertTrue(all(e["output_index"] == 0 for e in events[:5]))
        self.assertTrue(all(e["output_index"] == 1 for e in events[5:]))
        self.assertEqual(events[5]["item"]["id"], answer["id"])
        self.assertNotIn("description", json.dumps(result))
        self.send(RESPONSES, input=[USER, search, answer, USER])
        default, _ = self.send(RESPONSES, CALL, lookups=1, tools=[{"type": "web_search_preview"}])
        self.assertNotIn("sources", default["output"][0]["action"])

    def test_responses_usage_details(self):
        result, _ = self.send(RESPONSES, "draft</think>answer", reasoning={"effort": "high"})
        usage = result["usage"]
        count = usage["output_tokens_details"]["reasoning_tokens"]
        self.assertGreater(count, 0)
        self.assertLess(count, usage["output_tokens"])
        self.assertEqual(usage["input_tokens_details"]["cache_write_tokens"], 0)
        options = {"cache_salt": "offline-prefix", "input": "repeat" * 40}
        first, _ = self.send(RESPONSES, **options)
        second, _ = self.send(RESPONSES, **options)
        written = first["usage"]["input_tokens_details"]["cache_write_tokens"]
        self.assertGreater(written, 0)
        self.assertLessEqual(written, first["usage"]["input_tokens"])
        self.assertEqual(second["usage"]["input_tokens_details"]["cached_tokens"], written)
        self.assertEqual(second["usage"]["input_tokens_details"]["cache_write_tokens"], 0)


class Messages(Protocol):
    def test_large_tool_list(self):
        tools = [{"name": f"lookup_{i}", "input_schema": SCHEMA} for i in range(1023)]
        tools.append(MESSAGE_TOOL)
        count = MESSAGES + "/count_tokens"
        small, _ = self.send(count, tools=tools[:128])
        full, _ = self.send(count, tools=tools)
        self.assertGreater(full["input_tokens"], small["input_tokens"])
        answer = self.streamed(CALL, tools=tools)
        self.assertEqual(answer["usage"]["input_tokens"], full["input_tokens"])
        call, = answer["content"]
        self.assertEqual((call["name"], call["input"]), ("web_search", ARGS))

    def streamed(self, reply, **options):
        answer, events = self.send(MESSAGES, reply, stream=True, **options)
        self.assertEqual(events[0]["type"], "message_start")
        start = events[0]["message"]
        self.assertEqual((start["type"], start["role"]), ("message", "assistant"))
        self.assertEqual(start["id"], answer["id"])
        self.assertEqual(start["model"], answer["model"])
        self.assertEqual(start["content"], [])
        self.assertIsNone(start["stop_reason"])
        self.assertEqual(events[-2]["type"], "message_delta")
        for key in ("stop_reason", "stop_sequence"):
            self.assertEqual(events[-2]["delta"][key], answer[key])
        self.assertEqual(events[-2]["usage"], answer["usage"])
        self.assertEqual(events[-1]["type"], "message_stop")
        blocks = []
        active = None
        for event in events[1:-2]:
            self.assertEqual(event["index"], len(blocks))
            if event["type"] == "content_block_start":
                self.assertIsNone(active)
                active = event["content_block"].copy()
                partial = ""
            elif event["type"] == "content_block_delta":
                self.assertIsNotNone(active)
                delta = event["delta"]
                if delta["type"] == "input_json_delta":
                    partial += delta["partial_json"]
                else:
                    field = active["type"]
                    self.assertEqual(delta["type"], field + "_delta")
                    active[field] += delta[field]
            else:
                self.assertEqual(event["type"], "content_block_stop")
                self.assertIsNotNone(active)
                if partial:
                    active["input"] = json.loads(partial)
                blocks.append(active)
                active = None
        self.assertIsNone(active)
        self.assertEqual(blocks, answer["content"])
        return answer

    def test_stop_sequence(self):
        reply = TEXT + "<END>discard"
        options = {"stop_sequences": ["<END>"]}
        for answer in (self.streamed(reply, **options), self.send(MESSAGES, reply, **options)[0]):
            self.assertEqual(answer["content"], [{"type": "text", "text": TEXT}])
            self.assertEqual(answer["stop_reason"], "stop_sequence")
            self.assertEqual(answer["stop_sequence"], "<END>")

    def test_thinking_and_length(self):
        thinking = {"type": "adaptive"}
        answer = self.streamed("draft</think>answer", thinking=thinking)
        self.assertEqual([b["type"] for b in answer["content"]], ["thinking", "text"])
        self.assertEqual(answer["content"][-1]["text"], "answer")
        short = self.streamed("one two three</think>answer", thinking=thinking, max_tokens=1)
        self.assertEqual(short["stop_reason"], "max_tokens")
        self.assertFalse(any(b["type"] == "text" for b in short["content"]))

    def test_tool_result_then_reminder(self):
        answer = self.streamed(CALL, tools=[MESSAGE_TOOL])
        self.assertEqual(answer["stop_reason"], "tool_use")
        use, = answer["content"]
        self.assertEqual((use["type"], use["name"], use["input"]), ("tool_use", "web_search", ARGS))
        result = {"type": "tool_result", "tool_use_id": use["id"], "content": "Example"}
        history = [USER, {"role": "assistant", "content": [use]},
                   {"role": "user", "content": [result]}, REMINDER]
        self.check_reminder(history)

    def check_reminder(self, history):
        count, _ = self.send("messages/count_tokens", messages=history)
        self.assertGreater(count["input_tokens"], 0)
        follow = self.streamed(TEXT, messages=history)
        self.assertEqual(follow["usage"]["input_tokens"], count["input_tokens"])
        self.assertEqual(follow["stop_reason"], "end_turn")
        self.assertEqual(follow["content"][0]["text"], TEXT)

    def test_forced_search_then_replay(self):
        options = {"messages": [USER, REMINDER], "tools": [SERVER_TOOL],
                   "tool_choice": {"type": "tool", "name": "web_search"}}
        self.send("messages/count_tokens", **options)
        answer = self.streamed(CALL, lookups=1, **options)
        use, result, text = answer["content"]
        self.assertEqual((use["type"], use["input"]), ("server_tool_use", ARGS))
        self.assertEqual(result["type"], "web_search_tool_result")
        self.assertEqual(result["tool_use_id"], use["id"])
        self.assertEqual(result["content"][0]["url"], "https://example.org/")
        self.assertEqual(text["text"], "synthetic answer")
        self.assertEqual(answer["usage"]["server_tool_use"]["web_search_requests"], 1)
        history = [USER, REMINDER, {"role": "assistant", "content": [use, result]}, REMINDER]
        self.check_reminder(history)
        for invalid in ([use], [use, dict(result, tool_use_id="wrong")]):
            history[2]["content"] = invalid
            for route in (MESSAGES, "messages/count_tokens"):
                self.send(route, messages=history, error="tool_history")

    def test_invalid_endings(self):
        for route in (MESSAGES, "messages/count_tokens"):
            self.send(route, messages=[], error="request_no_turn")
            self.send(route, messages=[REMINDER], error="request_no_turn")
            self.send(route, messages=[USER, {"role": "assistant", "content": "done"}, REMINDER],
                      error="request_system_position")

    def test_unsupported_search_version(self):
        for kind in ("web_search_20260209", "web_search_20260318"):
            self.send(MESSAGES, tools=[dict(SERVER_TOOL, type=kind)], error="tool_search_unsupported")

    def test_messages_single_call_stream(self):
        choice = {"type": "auto", "disable_parallel_tool_use": True}
        result = self.streamed(CALL * 2, tools=[MESSAGE_TOOL], tool_choice=choice)
        call, = result["content"]
        self.assertEqual((call["type"], call["input"]), ("tool_use", ARGS))
        # Literal examples inside thinking must not stop the answer.
        answer = self.streamed(CALL + "</think>answer", tools=[MESSAGE_TOOL], tool_choice=choice,
                               thinking={"type": "adaptive", "display": "omitted"})
        self.assertEqual(answer["content"], [{"type": "text", "text": "answer"}])

    def test_messages_schema_variants(self):
        config = {"format": {"type": "json_schema", "schema": SCHEMA}}
        unconstrained, _ = self.send(MESSAGES, "plain text")
        self.assertEqual(unconstrained["content"][0]["text"], "plain text")
        self.send("messages/count_tokens", output_config=config)
        for display in ("omitted", "summarized"):
            with self.subTest(display=display):
                result = self.streamed("draft</think>" + JSON_REPLY, output_config=config,
                                       thinking={"type": "adaptive", "display": display})
                self.assertEqual(json.loads(result["content"][-1]["text"]), ARGS)
                self.assertEqual(len(result["content"]), 1 if display == "omitted" else 2)
        invalid = {"format": {"type": "json_schema", "schema": {"type": "object", "oneOf": []}}}
        for route in (MESSAGES, "messages/count_tokens"):
            self.send(route, output_config=invalid, error="request_format")
            self.send(route, output_config=config, tools=[MESSAGE_TOOL], error="request_format")


class UpstreamContracts(Protocol):
    """Provider guarantees originally identified by the strict compatibility audit."""

    def test_single_call(self):
        for route, tool in [(CHAT, CHAT_TOOL), (RESPONSES, RESPONSE_TOOL), (MESSAGES, MESSAGE_TOOL)]:
            with self.subTest(route=route):
                options = ({"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}
                           if route == MESSAGES else {"parallel_tool_calls": False})
                result, _ = self.send(route, CALL * 2, tools=[tool], **options)
                if route == CHAT:
                    count = len(result["choices"][0]["message"].get("tool_calls", []))
                elif route == RESPONSES:
                    count = sum(b["type"] == "function_call" for b in result["output"])
                else:
                    count = sum(b["type"] == "tool_use" for b in result["content"])
                self.assertLessEqual(count, 1)

    def test_chat_usage_null(self):
        _, events = self.send(CHAT, stream=True, stream_options={"include_usage": True})
        for chunk in events[:-1]:
            self.assertIn("usage", chunk)
            self.assertIsNone(chunk["usage"])

    def test_responses_fields(self):
        result, events = self.send(RESPONSES, stream=True)
        with self.subTest(part="envelope"):
            self.assertFalse({"tools", "tool_choice", "parallel_tool_calls"} - result.keys())
        with self.subTest(part="usage"):
            self.assertIn("reasoning_tokens", result["usage"].get("output_tokens_details", {}))
        with self.subTest(part="cache"):
            self.assertIn("cache_write_tokens", result["usage"]["input_tokens_details"])
        with self.subTest(part="text"):
            for event in events:
                if event["type"] in ("response.output_text.delta", "response.output_text.done"):
                    self.assertIsInstance(event.get("logprobs"), list)

    def test_responses_search_item(self):
        result, _ = self.send(RESPONSES, CALL, tools=[{"type": "web_search"}], lookups=1)
        self.assertIn("web_search_call", [item["type"] for item in result["output"]])

    def test_messages_omitted_thinking(self):
        result, events = self.send(MESSAGES, "draft</think>answer", stream=True,
                                   thinking={"type": "adaptive", "display": "omitted"})
        self.assertFalse(any(b.get("thinking") for b in result["content"]))
        self.assertFalse(any(e.get("delta", {}).get("thinking") for e in events))

    def test_messages_schema(self):
        output = {"format": {"type": "json_schema", "schema": SCHEMA}}
        result, _ = self.send(MESSAGES, "plain text", output_config=output)
        try:
            value = json.loads(result["content"][0]["text"])
        except json.JSONDecodeError:
            self.fail("Messages returned plain text despite output_config.format")
        self.assertIsInstance(value, dict)
        self.assertEqual(set(value), {"query"})
        self.assertIsInstance(value["query"], str)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check_protocol")
    parser.add_argument("config", nargs="?", help="Use a checkpoint tokenizer instead of the byte fixture")
    parser.add_argument("--strict", action="store_true", help="Also verify the upstream field and tool contracts used in CI")
    args = parser.parse_args()
    classes = [ChatCompletions, Responses, Messages]
    if args.strict:
        classes.append(UpstreamContracts)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in classes)
    with tempfile.TemporaryDirectory() as tmp:
        config = args.config or byte_tokenizer(Path(tmp))
        with subprocess.Popen([args.check_protocol, config, "--audit"], text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
            Protocol.worker = worker
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            worker.stdin.close()
            status = worker.wait(timeout=15)
    if status or not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
