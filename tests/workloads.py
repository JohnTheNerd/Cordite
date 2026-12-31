"""Synthetic integration workloads."""
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import http.client
import json
import os
import re
import sys
import threading
import time
import uuid

from release import ROOT, check, report


def query(text):
    return [{"role": "user", "content": text}]


def solo_http(server):
    """One warmup and six paired seeds per prompt. Never log generated content."""
    import hashlib
    from statistics import median

    for length, bins, pad in ((1024, 49, 45), (8192, 423, 120), (16384, 846, 287)):
        prompt = "\n".join(
            f"Bin {j:03d} has {(j * 19 + 73) % 117} yellow cylinders and {(j * 11 + 5) % 101} green cubes."
            for j in range(1, bins + 1))
        prompt += " X" * pad + ("\nWrite a numbered inventory giving each bin number and the total "
                                "number of objects in that bin. Start at 01.")
        samples = []
        for index, seed in enumerate((42, 42, 43, 44, 45, 46, 47)):
            before = server.metrics()
            response = server.call("/v1/chat/completions", dict(
                model=server.model, messages=query(prompt), seed=seed, reasoning_effort="xhigh",
                max_tokens=192, cache_salt=""))
            after = server.metrics()
            usage = response["usage"]
            check(usage["prompt_tokens"] == length and usage["completion_tokens"] == 192
                  and usage["prompt_tokens_details"]["cached_tokens"] == 0, "Changed inventory extent")
            msg = response["choices"][0]["message"]
            digest = hashlib.sha256(json.dumps(msg, sort_keys=True).encode()).hexdigest()
            counts = {}
            for field in ("requests", "errors", "mtp_rounds", "mtp_proposed_tokens", "mtp_accepted_tokens"):
                key = f"cordite_{field}_total"
                counts[field] = after[key] - before[key]
            check(counts["requests"] == 1 and not counts["errors"] and counts["mtp_rounds"] > 0,
                  "Unexpected traffic or inactive MTP")
            sample = dict(prefill=usage["prefill_tokens_per_second"],
                          decode=usage["decode_tokens_per_second"], digest=digest, seed=seed, **counts)
            samples.append(sample)
            report(stage="solo_sample", prompt=length, warmup=index == 0, **sample)
        check(samples[0]["digest"] == samples[1]["digest"], "Seeded replay changed")
        report(stage="solo_median", prompt=length,
               **{key: median(x[key] for x in samples[1:]) for key in ("decode", "prefill", "mtp_rounds")})


def context_cases(model, max_length=261120):
    """Build the synthetic requests used in live and isolated comparisons."""
    sizes = {
        1024: ((48, 54), (48, 58), (40, 67)),
        8192: ((426, 53), (426, 57), (418, 66)),
        16384: ((858, 48), (858, 52), (849, 81)),
        65536: ((3326, 54), (3327, 37), (3320, 35)),
        261120: ((12970, 67), (12970, 71), (12963, 75)),
    }
    tasks = [
        ("writing", "Write a 700-word short story about a lighthouse keeper who hears a familiar voice in the fog."),
        ("code", "Implement a Python LRU cache with TTL, type hints and pytest tests. Show complete code."),
        ("tools", "Call lookup_bin with the integer bin number 42. Return only the client function call."),
    ]
    for length, shapes in sizes.items():
        if length > max_length:
            continue
        for (kind, task), (bins, pad) in zip(tasks, shapes):
            lines = "\n".join(
                f"Bin {j:03d} has {(j * 19 + 73) % 117} yellow cylinders and {(j * 11 + 5) % 101} green cubes."
                for j in range(1, bins + 1))
            text = "Background inventory:\n" + lines + " X" * pad + "\nEnd of background. Task:\n" + task
            body = dict(model=model, reasoning_effort="xhigh", seed=42, max_tokens=192,
                        cache_salt="", messages=query(text))
            if kind == "tools":
                body["tools"] = [dict(type="function", function=dict(
                    name="lookup_bin", description="Look up a numbered bin.",
                    parameters=dict(type="object", properties=dict(number=dict(type="integer")),
                                    required=["number"])))]
            yield length, kind, body


def context_http(server):
    """Synthetic xhigh cases, exact request sizes, no external tool execution."""
    import hashlib

    for length, kind, body in context_cases(server.model):
        before = server.metrics()
        result = server.call("/v1/chat/completions", body, timeout=360)
        after = server.metrics()
        usage = result["usage"]
        check(usage["prompt_tokens"] == length and usage["completion_tokens"] > 1
              and usage["prompt_tokens_details"]["cached_tokens"] == 0, "Unexpected context extent")
        msg = result["choices"][0]["message"]
        if kind == "tools":
            calls = msg.get("tool_calls") or []
            check(len(calls) == 1 and calls[0]["function"]["name"] == "lookup_bin"
                  and json.loads(calls[0]["function"]["arguments"]) == {"number": 42},
                  "Expected a single typed client call")
            calls[0].pop("id", None)  # Request-specific metadata.
        digest = hashlib.sha256(json.dumps(msg, sort_keys=True).encode()).hexdigest()
        counts = {k: after[f"cordite_{k}_total"] - before[f"cordite_{k}_total"]
                  for k in ("requests", "errors", "mtp_rounds", "mtp_proposed_tokens", "mtp_accepted_tokens")}
        check(counts["requests"] == 1 and not counts["errors"] and counts["mtp_rounds"] > 0,
              "Unexpected traffic or inactive MTP")
        report(stage="context_sample", prompt=length, task=kind, generated=usage["completion_tokens"],
               prefill=usage["prefill_tokens_per_second"], decode=usage["decode_tokens_per_second"],
               digest=digest, **counts)
def historical(server):
    """Replay the dual-3090 warmup table. Only compare timed work after loading."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from baseline import CODE, WRITING

    def run(prompt, count=384, greedy=False):
        sampling = dict(temperature=0, ignore_eos=True, max_new_tokens=count)
        if not greedy:
            sampling.update(temperature=1., top_k=20, top_p=.95)
        key = "text" if isinstance(prompt, str) else "input_ids"
        body = {key: prompt, "sampling_params": sampling, "cache_salt": uuid.uuid4().hex}
        meta = server.call("/generate", body, timeout=300)["meta_info"]
        check(meta["cached_tokens"] == 0 and meta["completion_tokens"] == count
              and meta["kv_storage"] == "bf16", "Unexpected historical run")
        if key == "input_ids":
            check(meta["prompt_tokens"] == len(prompt), "Truncated prefill")
        return meta

    def pooled(times):
        return len(times) * 383 / sum(times)

    groups = {"writing": WRITING, "code": CODE}
    totals = {kind: [] for kind in groups}
    for trial in (1, 2):
        run(WRITING[0], 96)
        seconds = sum(run([1000 + (i * 7919 + seed) % 30001 for i in range(16384)], 16)
                      ["time_to_first_token"] for seed in range(3))
        report(stage="historical_prefill", trial=trial, tps=49152 / seconds)
        for kind, prompts in groups.items():
            times = [383 / run(p)["completion_tokens_per_second"] for p in prompts]
            totals[kind].extend(times)
            report(stage="historical_sampled", trial=trial, kind=kind, tps=pooled(times))
    for kind in ("code", "writing"):
        times = [383 / run(groups[kind][i], greedy=True)["completion_tokens_per_second"]
                 for _ in range(2) for i in (1, 3, 6)]
        report(stage="historical_pooled", kind=kind, sampled=pooled(totals[kind]), greedy=pooled(times))


def fixture(fmt, a, b):
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (640, 384), a)
    ImageDraw.Draw(image).rectangle((320, 0, 639, 383), fill=b)
    buf = io.BytesIO()
    image.save(buf, fmt)
    return base64.b64encode(buf.getvalue()).decode()


def colors(text, expected):
    words = re.findall(r"\b(?:blue|red|green|yellow)\b", text.lower())
    check(words[:2] == list(expected), "Spatial image answer mismatch")


# Synthetic continuation up to the first label. Keep this independent of
# current generation so changing an earlier token cannot move the test.
LABEL_CONTINUATION = (
    "The user is asking to fetch three URLs in parallel.</think>"
    "I'll fetch all three URLs in parallel:<tool_call>\n<function=fetch_url>\n"
    "<parameter=url>\nhttps://example.org/\n</parameter>\n<parameter=__labels__>\n")


def tool_label_fixture():
    """Synthetic client tools. Never execute generated calls."""
    label = dict(
        type="object",
        description=("Short UI labels in English for the action and its subject, avoiding technical "
                     "function names. Use up to eight words each, without a trailing period."),
        properties=dict(running=dict(type="string", description="Label for the current action."),
                        completed=dict(type="string", description="Label for the completed action.")),
        required=["running", "completed"], additionalProperties=False,
    )

    def fn(name, description, key):
        props = {"__labels__": label, key: {"type": "string"}}
        if key == "query":
            props["count"] = dict(anyOf=[dict(type="integer"), dict(type="null")], default=None)
        params = dict(type="object", properties=props, required=["__labels__", key])
        return dict(type="function", function=dict(name=name, description=description, parameters=params))

    tools = [fn("search_web", "Search public web results for current information.", "query"),
             fn("fetch_url", "Fetch the text content of a web page at the provided URL.", "url"),
             fn("fetch_document", "Fetch provided document", "id"),
             fn("query_knowledge_bases", "Look up private knowledge for a named topic", "query")]
    prompt = ("Open https://example.org/ and https://example.com/ and https://example.net/ "
              "and compare. Call fetch_url in parallel.")
    return dict(messages=query(prompt), tools=tools, reasoning_effort="high")


def check_client_call(call, expected):
    """Check the caller-visible contract before any mock tool can run."""
    check(call.get("type") == "function" and call.get("id"), "Missing function call identity")
    fn = call["function"]
    check(fn["name"] == expected, "Wrong function selected")
    args = json.loads(fn["arguments"])
    key = "query" if expected == "search_web" else "url"
    fields = {"__labels__", key}
    if key == "query":
        fields.add("count")
    check(isinstance(args, dict) and set(args) <= fields, "Undeclared argument")
    check(isinstance(args.get(key), str) and args[key].strip(), "Missing or empty primary argument")
    check(args.get("count") is None or type(args["count"]) is int, "Wrong optional count type")
    labels = args.get("__labels__")
    check(isinstance(labels, dict) and set(labels) == {"running", "completed"} and
          all(isinstance(s, str) and 0 < len(s.strip()) <= 120 for s in labels.values()),
          "Invalid progress label object")
    return args[key]


def read_tool_stream(lines):
    calls, reason, usage, done = [], None, None, False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        check("error" not in event, "Tool stream returned an error")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event["choices"]:
            check(reason is None, "Stream continued after finish")
            for call in choice["delta"].get("tool_calls", []):
                check(call["index"] == len(calls), "Missing, repeated or split tool delta")
                calls.append({k: call[k] for k in ("type", "function", "id")})
            reason = choice.get("finish_reason")
    check(done and reason == "tool_calls" and calls and usage and usage["completion_tokens"] > 0,
          "Incomplete tool stream")
    check(len({c["id"] for c in calls}) == len(calls), "Repeated call ID")
    return calls


def tool_inference_strict(server):
    """Repeat the client workload with explicitly strict Chat function schemas."""
    fixture = tool_label_fixture()
    for tool in fixture["tools"]:
        fn = tool["function"]
        fn["strict"] = True
        schema = fn["parameters"]
        props = schema["properties"]
        schema.update(additionalProperties=False, required=list(props))
        if "count" in props:
            props["count"] = {"type": ["integer", "null"]}
    tool_inference(server, fixture)


def tool_inference(server, fixture=None):
    """Run generated calls, real SSE framing and mock result turns. Never dispatch a tool."""
    if fixture is None:
        fixture = tool_label_fixture()
    cases = [
        ("Use fetch_url to read https://example.org/ and summarize the page.", "fetch_url"),
        ("Search the internet for the first moon landing.", "search_web"),
        (fixture["messages"][0]["content"], "fetch_url"),
        ("Search online for paper notebooks in bulk then compare prices for bulk pencils. "
         "Use distinct search calls.", "search_web"),
    ]
    errors = []
    total = parallel = 0
    for i in range(24):
        prompt, expected = cases[i % len(cases)]
        body = dict(fixture, messages=query(prompt), max_tokens=1400, seed=254 + i,
                    stream=True, reasoning_effort=("xhigh", "off", "high")[(i // 4) % 3])
        if i % 4 == 1:
            body["stop_token_ids"] = [248059]
        if i >= 8:
            body.update(temperature=.7, top_p=.8, top_k=20, speculative_rejection=i >= 16)
        if i >= 12:
            body["cache_salt"] = ""
        info = server.call("/server_info")
        check(not any(info[k] for k in ("active_requests", "waiting_requests", "paused_requests")),
              "Tool inference needs an idle server")
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=120)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {"x-api-key": server.key, "Content-Type": "application/json"})
            response = conn.getresponse()
            check(response.status == 200, "Tool request rejected")
            calls = read_tool_stream(response)
            values = [check_client_call(c, expected) for c in calls]
            if expected == "fetch_url":
                wanted = set(re.findall(r"https://example\.\w+/", prompt))
                check(set(values) == wanted and len(values) == len(wanted), "Incorrect URL arguments")
            total += len(calls)
            parallel += len(calls) > 1
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            errors.append(i)
            report(stage="tool_case", case=i, error=str(exc) if isinstance(exc, RuntimeError)
                   else type(exc).__name__)
        finally:
            conn.close()
    report(stage="tool_streams", strict=all(t["function"].get("strict", False) for t in fixture["tools"]),
           cases=24, failed=errors, calls=total, parallel=parallel)
    check(not errors and parallel, "Generated tool call regression")

    # Require a result-dependent answer with a value absent from the request.
    for name, instruction, venue in (
        ("fetch_url", "Use fetch_url to read https://example.org/schedule.", "Juniper Hall"),
        ("search_web", "Use search_web to find the Larkspur Kite Fair schedule.", "Marigold Park"),
    ):
        request = query(instruction + " What is the venue for the Larkspur Kite Fair? Return only its name.")
        settings = dict(tools=fixture["tools"], temperature=0, reasoning_effort="off", max_tokens=400)
        path = "/v1/chat/completions"
        turn = server.call(path, dict(settings, messages=request))["choices"][0]["message"]
        calls = turn["tool_calls"]
        check(len(calls) == 1, "Expected one mock result")
        check_client_call(calls[0], name)
        history = request + [turn, dict(role="tool", tool_call_id=calls[0]["id"],
                                        content="Larkspur Kite Fair schedule. Venue is " + venue + ".")]
        answer = server.call(path, dict(settings, messages=history))["choices"][0]["message"]
        check(not answer.get("tool_calls") and venue in (answer.get("content") or ""),
              "Model missed the mock result or repeated a tool call")
    report(stage="tool_result_turns", passed=2)


def tool_numerics(server):
    """Compare raw tokens before the tool decoder. A difference warrants investigation."""
    ids = server.call("/tokenize", tool_label_fixture())["tokens"]

    def generate(prefix, count, temp):
        sampling = dict(seed=264, temperature=temp, top_p=.8, top_k=20,
                        speculative_rejection=False, max_new_tokens=count)
        return server.call("/generate", dict(input_ids=prefix, sampling_params=sampling,
                                             cache_salt=""))["output_ids"]

    fixed = server.call("/tokenize", dict(text=LABEL_CONTINUATION, add_special_tokens=True))["tokens"]
    check(len(ids) == 848 and len(fixed) == 52, "Tool boundary fixture moved")
    history = ids + fixed
    pinned = []
    for n in range(892, 901):
        trial = generate(history[:n], 901 - n, 0)
        pinned.append(trial[-1] if trial and trial[:-1] == history[n:] else None)
    report(stage="tool_boundary", prefill_start=892, prefill_end=900, greedy_token_ids=pinned)

    output = generate(ids, 650, .7)
    raw = server.call("/detokenize", dict(input_ids=output))["text"]
    marker = "<parameter=__labels__>\n"
    check(marker in raw, "Missing raw label boundary")
    prefix = raw[:raw.index(marker) + len(marker)]
    offset = len(server.call("/tokenize", dict(text=prefix, add_special_tokens=True))["tokens"])
    check(offset >= 8 and len(output) > offset and
          server.call("/detokenize", dict(input_ids=output[:offset]))["text"] == prefix,
          "Raw boundary is not aligned to a token")
    destination = getattr(getattr(server, "args", None), "export_boundary", None)
    if destination:
        with destination.open("x") as f:
            json.dump(ids + output[:offset], f)
    next_ids = []
    for n in range(offset - 8, offset + 1):
        trial = generate(ids + output[:n], offset - n + 1, 0)
        check(trial and trial[:-1] == output[n:offset], "Greedy history diverged before comparison")
        next_ids.append(trial[-1])
    report(stage="tool_numerics", prefill_start=len(ids) + offset - 8,
           prefill_end=len(ids) + offset, greedy_token_ids=next_ids)
    check(len(set(next_ids)) == 1, "Greedy prediction changed at identical token history")
    # Both reference checkpoints rank the same merged object opener first.
    check(pinned == [4754] * 9, "Raw label history differs from the Transformers prediction")


def clients(server):
    # The test process owns no real credentials. Use loopback without proxy inheritance.
    for key in list(os.environ):
        if key.startswith(("ANTHROPIC_", "OPENAI_")):
            del os.environ[key]
    import openai
    import anthropic
    report(stage="clients", openai=openai.__version__, anthropic=anthropic.__version__)
    opts = dict(api_key=server.key, max_retries=0, timeout=120)
    oa = openai.OpenAI(base_url=server.url + "/v1", http_client=openai.DefaultHttpxClient(trust_env=False), **opts)
    ant = anthropic.Anthropic(base_url=server.url, http_client=anthropic.DefaultHttpxClient(trust_env=False), **opts)
    q = query("What is the capital of France? Reply in one word.")
    params = dict(model=server.model, temperature=0, max_tokens=64)
    direct = dict(extra_body={"reasoning_effort": "off", "presence_penalty": 0})
    ant_params = dict(model=server.model, max_tokens=64, extra_body={**direct["extra_body"], "temperature": 0})
    with oa, ant:
        check(server.model in [m.id for m in oa.models.list().data], "Model discovery")
        chat = oa.chat.completions.create(messages=q, **params, **direct)
        msg = chat.choices[0].message
        check("paris" in msg.content.lower() and not getattr(msg, "reasoning_content", None),
              "Direct answer or reasoning leak")
        with oa.chat.completions.stream(messages=q, stream_options={"include_usage": True},
                                        **params, **direct) as events:
            streamed = events.get_final_completion()
        check(streamed.choices[0].message.content == msg.content and
              streamed.usage.total_tokens == chat.usage.total_tokens, "Chat stream or usage")
        raw = oa.completions.create(prompt="The capital of France is", stream=True, **params)
        check("paris" in "".join(c.choices[0].text for c in raw if c.choices).lower(), "Completion stream")
        with oa.responses.stream(input=q, model=server.model, temperature=0, max_output_tokens=64,
                                 reasoning={"effort": "none"}) as events:
            finished = events.get_final_response()
        check(finished.status == "completed" and "paris" in finished.output_text.lower()
              and finished.usage.input_tokens > 0, "Responses SDK assembly")
        tokens = ant.messages.count_tokens(model=server.model, messages=q, **direct)
        with ant.messages.stream(messages=q, **ant_params) as events:
            text = "".join(events.text_stream)
            final = events.get_final_message()
        check("paris" in text.lower() and final.content[0].text == text and final.stop_reason == "end_turn"
              and final.usage.input_tokens == tokens.input_tokens, "Messages stream or token count")
        report(stage="sdk_text", passed=True)
        tool = dict(name="get_weather", description="Look up the weather",
                    parameters=dict(type="object", properties={"city": {"type": "string"}},
                                    required=["city"], additionalProperties=False))
        request = query("Use get_weather to check the weather in Paris.")
        tools = [{"type": "function", "function": tool}]
        with oa.chat.completions.stream(messages=request, tools=tools, **params, **direct) as events:
            assistant = events.get_final_completion().choices[0].message
        call = assistant.tool_calls[0]
        check(call.id and call.function.name == tool["name"] and
              json.loads(call.function.arguments) == {"city": "Paris"}, "Chat tool fragments")
        answer = "It is snowing in Paris."
        history = request + [assistant.model_dump(exclude_none=True),
                             dict(role="tool", tool_call_id=call.id, content=answer)]
        reply = oa.chat.completions.create(messages=history, **params, **direct)
        check("snow" in reply.choices[0].message.content.lower(), "Chat tool-result history")
        with oa.responses.stream(input=request, tools=[{"type": "function", **tool}],
                                 model=server.model, temperature=0, max_output_tokens=96,
                                 reasoning={"effort": "none"}) as events:
            fc = next(item for item in events.get_final_response().output if item.type == "function_call")
        check(fc.name == tool["name"] and json.loads(fc.arguments) == {"city": "Paris"}, "Responses arguments")
        followup = request + [fc.model_dump(exclude_none=True),
                              dict(type="function_call_output", call_id=fc.call_id, output=answer)]
        result = oa.responses.create(model=server.model, input=followup, reasoning={"effort": "none"},
                                     temperature=0, max_output_tokens=96)
        check("snow" in result.output_text.lower(), "Responses tool-result history")
        ant_tools = [dict(name=tool["name"], description=tool["description"], input_schema=tool["parameters"])]
        with ant.messages.stream(messages=request, tools=ant_tools, **ant_params) as events:
            result = events.get_final_message()
        use = next(part for part in result.content if part.type == "tool_use")
        check(result.stop_reason == "tool_use" and use.name == tool["name"] and use.input == {"city": "Paris"},
              "Messages tool fragments")
        history = request + [dict(role="assistant", content=[part.model_dump(exclude_none=True) for part in result.content]),
                             dict(role="user", content=[dict(type="tool_result", tool_use_id=use.id, content=answer)])]
        reply = ant.messages.create(messages=history, **ant_params)
        check(any("snow" in b.text.lower() for b in reply.content if b.type == "text"),
              "Messages tool-result history")
        report(stage="sdk_tool_roundtrips", passed=True)
        labeled = server.call("/v1/chat/completions", dict(
            tool_label_fixture(), seed=264, temperature=.7, top_p=.8, top_k=20,
            speculative_rejection=False, max_tokens=1024, cache_salt=""))
        calls = labeled["choices"][0]["message"]["tool_calls"]
        check(calls, "Missing labeled tool call")
        for item in calls:
            fn = item["function"]
            args = json.loads(fn["arguments"])
            labels = args.get("__labels__")
            check(fn["name"] == "fetch_url" and isinstance(args.get("url"), str)
                  and isinstance(labels, dict) and set(labels) == {"running", "completed"}
                  and all(isinstance(v, str) and v.strip() for v in labels.values()),
                  "Incorrect client label shape")
        report(stage="client_labels", calls=len(calls))
        instruction = "Name the colors of the left half and the right half, in that order. Only two color names."
        for fmt, pair in (("JPEG", ("red", "blue")), ("PNG", ("yellow", "green")), ("WEBP", ("blue", "red"))):
            data = fixture(fmt, *pair)
            media = "image/" + fmt.lower()
            url = "data:" + media + ";base64," + data
            if fmt == "JPEG":
                parts = [dict(type="image_url", image_url=dict(url=url)), dict(type="text", text=instruction)]
                text = oa.chat.completions.create(messages=query(parts), **params, **direct).choices[0].message.content
            elif fmt == "PNG":
                parts = [dict(type="input_image", image_url=url), dict(type="input_text", text=instruction)]
                text = oa.responses.create(model=server.model, input=query(parts), temperature=0,
                                           reasoning={"effort": "none"}, max_output_tokens=64).output_text
            else:
                parts = [dict(type="image", source=dict(type="base64", media_type=media, data=data)),
                         dict(type="text", text=instruction)]
                text = ant.messages.create(messages=query(parts), **ant_params).content[0].text
            colors(text, pair)
            report(stage="sdk_spatial_vision", format=fmt, passed=True)


def retrieval_fixture(encode, length, percent):
    # Ask for a specific record among distractors. Build the exact prompt by
    # token ID, avoiding a nominal text-length estimate or output reservation.
    check(256 <= length <= 1048544 and 0 <= percent <= 100, "Invalid context or needle depth")
    head = encode("The secret color for the oak tree is yellow.\n")
    key = encode("The secret color for the willow tree is orange.\n")
    end = encode("The secret color for the maple tree is green.\nThe secret color for the willow tree is")
    filler = encode(" sky")
    check(len(filler) == 1, "Unexpected filler tokenization")
    space = length - len(head) - len(key) - len(end)
    check(space >= 0, "Fixture overflow")
    offset = space * percent // 100
    return head + filler * offset + key + filler * (space - offset) + end, len(head) + offset


def wait_bf16(server):
    end = time.monotonic() + 30
    while time.monotonic() < end:
        info = server.call("/server_info")
        if info["kv_storage"] == "bf16" and not info["active_requests"] and not info["waiting_requests"]:
            return info
        time.sleep(.1)
    raise RuntimeError("Server did not return to idle BF16")


def retrieval(server):
    length = server.args.length
    encode = lambda text: server.call("/tokenize", {"text": text})["tokens"]
    ids, offset = retrieval_fixture(encode, length, server.args.needle_percent)
    check(len(ids) == length, "Context accounting")
    report(stage="retrieval_start", input_tokens=length, offset=offset, max_output_tokens=32)
    result = server.call("/generate", dict(input_ids=ids, sampling_params=dict(max_new_tokens=32,
                         temperature=0)), timeout=10800)
    info = result["meta_info"]
    check(info["prompt_tokens"] == length and info["cached_tokens"] == 0 and info["completion_tokens"] > 0,
          "Retrieval did not consume the complete fresh input")
    expected = "bf16" if length + info["completion_tokens"] <= 262144 else "fp8_e5m2"
    check(info["kv_storage"] == expected, "Wrong KV storage")
    first = re.search(r"[a-z]+", result["text"].lower())
    hit = bool(first and first.group() == "orange")
    report(stage="retrieval", input_tokens=length, offset=offset, matched=hit, kv=expected,
           ttft_s=info["time_to_first_token"], prefill_tps=length / info["time_to_first_token"])
    check(hit, "Wrong record retrieved")
    # Re-enter the short tier and check for stale state.
    wait_bf16(server)
    after = server.call("/v1/chat/completions", dict(messages=query("What is the capital of France? One word."),
                        reasoning_effort="off", temperature=0, max_tokens=16))
    check("paris" in after["choices"][0]["message"]["content"].lower(), "Post-retrieval isolation")
    restored = server.call("/server_info")
    budget = 3341 if server.args.hot_mib in ("auto", "device") else server.args.hot_mib
    check(restored["engram_hot_mib"] == min(budget, restored["engram_capacity_mib"]),
          "Hot tier was not restored")
    report(stage="post_retrieval", passed=True)


def stress(server):
    """Compare isolated deterministic results with concurrent and interrupted replays."""
    check(server.args.seconds > 0, "Expected positive stress duration")
    samples = []
    for i in range(8):
        text = ("A journey through the mountains. " * (11 + i)
                + f"\nChapter {i + 1}\nThe story begins")
        params = dict(temperature=1., top_p=.95, top_k=64 if i == 7 else 20, seed=314 + i,
                      presence_penalty=1.5 if i == 5 else 0, frequency_penalty=.5 if i == 6 else 0,
                      max_new_tokens=96, ignore_eos=True, speculative_rejection=False)
        samples.append(dict(text=text, sampling_params=params, cache_salt=f"scope-{i}"))
    image = fixture("PNG", "red", "blue")
    parts = [dict(type="image_url", image_url=dict(url="data:image/png;base64," + image)),
             dict(type="text", text="Name the two colors from left to right. Only color names.")]
    visual = dict(messages=query(parts), reasoning_effort="off", temperature=0, max_tokens=24,
                  cache_salt="vision")
    expected = [server.call("/generate", sample)["output_ids"] for sample in samples]
    check(all(len(ids) == 96 for ids in expected), "Short isolated sample")
    initial = server.metrics()
    start = time.monotonic()
    round_id = total = cancellations = images = 0
    rss = []

    def run(i, barrier, scenario):
        barrier.wait(timeout=15)
        if scenario == "cancel" and i == 0:
            import http.client
            # Ensure the job is really decoding before cancelling it.
            rid = f"abort-{round_id}"
            params = dict(max_new_tokens=4096, ignore_eos=True, temperature=0)
            stream = dict(text=samples[i]["text"], sampling_params=params, stream=True, rid=rid)
            client = http.client.HTTPConnection("127.0.0.1", server.port, timeout=120)
            try:
                client.request("POST", "/generate", json.dumps(stream), {"x-api-key": server.key})
                response = client.getresponse()
                check(response.status == 200 and response.readline().startswith(b"data:"), "No stream")
                result = server.call("/abort_request", dict(rid=rid))
                check(result["status"] == "cancelled" and b"cancelled" in response.read(), "Abort failure")
            finally:
                client.close()
            return 0
        if scenario == "image" and i == 1:
            result = server.call("/v1/chat/completions", visual)
            colors(result["choices"][0]["message"]["content"], ("red", "blue"))
            return 0
        sample = samples[i % 8].copy()
        if scenario == "evict":
            sample["cache_salt"] = f"evict-{round_id}-{i}"
        result = server.call("/generate", sample)
        if scenario == "evict":
            check(result["meta_info"]["cached_tokens"] == 0, "Cross-salt reuse")
        check(result["output_ids"] == expected[i % 8], f"Token drift in round {round_id}, lane {i}")
        return len(result["output_ids"])

    # Always cover one complete cycle. The oversubscribed burst tests queuing.
    scenarios = [("repeat", 8), ("image", 8), ("cancel", 8), ("evict", 10), ("repeat", 2)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        while round_id < len(scenarios) or time.monotonic() - start < server.args.seconds:
            scenario, width = scenarios[round_id % len(scenarios)]
            barrier = threading.Barrier(width)
            pending = [pool.submit(run, i, barrier, scenario) for i in range(width)]
            total += sum(f.result(timeout=150) for f in pending)
            cancellations += int(scenario == "cancel")
            images += int(scenario == "image")
            snap = server.call("/server_info")
            check(snap["active_requests"] == 0, "Stuck work after burst")
            status = (server.process_path / "status").read_text()
            rss.append(next(int(line.split()[1]) // 1024 for line in status.splitlines() if line.startswith("VmRSS:")))
            round_id += 1
            if round_id % 10 == 0:
                report(stage="burst", rounds=round_id, rss_mib=rss[-1], checked_tokens=total)
    metrics = server.metrics()
    delta = {k: v - initial[k] for k, v in metrics.items()}
    elapsed = time.monotonic() - start
    check(snap["max_batch"] == 8, "Eight-way graph did not run")
    check(delta["cordite_cancelled_total"] == cancellations, "Cancellation counter mismatch")
    check(delta["cordite_cached_tokens_total"] > 0, "No prefix hits")
    if server.args.hot_mib:
        if server.call("/server_info")["tensor_prefill_rows"]:
            # Wide graphs assemble hot rows synchronously. The lookahead
            # counter only tracks the scalar 32-row path.
            check(delta["cordite_engram_hot_hits_total"] + delta["cordite_engram_upload_rows_total"] > 0,
                  "No hot rows used")
        else:
            check(delta["cordite_engram_prefetched_chunks_total"] > 0, "No staged chunks")
    report(stage="stress", seconds=round(elapsed, 2), rounds=round_id, checked_tokens=total,
           sampled_peak_rss_mib=max(rss), initial_rss_mib=rss[0], final_rss_mib=rss[-1],
           cancellations=cancellations, visual_requests=images, max_batch=snap["max_batch"],
           counter_deltas=delta)


def bfcl_method(expression, instances):
    """BFCL V4 simulator adapter. Only public bound methods with literal inputs."""
    import ast
    import inspect
    call = ast.parse(expression, mode="eval").body
    check(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and
          isinstance(call.func.value, ast.Name) and not call.func.attr.startswith("_"),
          "Expected a simulator method")
    instance = instances[call.func.value.id]
    target = getattr(instance, call.func.attr)
    check(inspect.ismethod(target) and target.__self__ is instance, "Unknown simulator method")
    args = [ast.literal_eval(arg) for arg in call.args]
    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    check(None not in kwargs and len(kwargs) == len(call.keywords), "Unexpected keywords")
    return target(*args, **kwargs)


def bfcl_failure(error, request):
    # Never retain exception text, HTTP bodies or generated arguments.
    code = getattr(error, "code", None)
    if not isinstance(code, str) or code not in {
        "tool_history", "tool_format", "tool_incomplete", "tool_truncated",
        "tool_undeclared", "tool_duplicate_argument", "tool_missing_argument",
        "tool_argument_type", "tool_search_unsupported", "tool_schema",
    }:
        code = type(error).__name__
    status = getattr(error, "status_code", None)
    return dict(request=request, status=status if type(status) is int else None, code=code)


def bfcl_pilot(entries):
    """Choose by public case ID alone, independently of model scores and RNG."""
    import hashlib
    return sorted(entries, key=lambda e: hashlib.sha256(e["id"].encode()).digest())[:10]


def bfcl_settings(effort="xhigh", max_tokens=None):
    """Sample with the Qwen4 model card preset for the requested mode."""
    thinking = effort != "off"
    if max_tokens is None:
        max_tokens = 8192 if thinking else 768
    return dict(temperature=1. if thinking else .7, top_p=.95 if thinking else .8,
                presence_penalty=0. if thinking else 1.5, frequency_penalty=0, max_tokens=max_tokens,
                extra_body=dict(reasoning_effort=effort, top_k=20, min_p=0., repetition_penalty=1.))


def bfcl(server):
    """Run the full multi-turn split or an isolated diagnostic offline."""
    import contextlib
    import copy
    import importlib.metadata
    from collections import Counter
    import httpx
    from bfcl_eval.constants.eval_config import PACKAGE_ROOT
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils as simulator
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
    from bfcl_eval.utils import populate_test_cases_with_predefined_functions

    check(importlib.metadata.version("bfcl-eval") == "2026.3.23", "Unexpected BFCL version")
    categories = ("base", "miss_func", "miss_param", "long_context")
    if server.args.bfcl_category:
        categories = (server.args.bfcl_category,)
    pilot = getattr(server.args, "bfcl_pilot", False)
    settings = bfcl_settings(server.args.bfcl_effort or "xhigh", server.args.bfcl_max_tokens)
    report(stage="bfcl_settings", pilot=pilot, workers=4, **settings)
    started = time.monotonic()
    totals = Counter()
    allowed = {"GorillaFileSystem", "MathAPI", "MessageAPI", "TwitterAPI", "TicketAPI",
               "TradingBot", "TravelAPI", "VehicleControlAPI"}
    local = threading.local()
    # The upstream simulator normally uses Python eval. Give it a restricted
    # dispatcher scoped to one episode instead. Never evaluate generated code.
    def dispatch(expression):
        return bfcl_method(expression, {k: v for k, v in vars(simulator).copy().items()
                                      if k.endswith("_instance") and local.marker in k})

    class LocalHandler(OpenAICompletionsHandler):
        requests_sent = 0

        def _build_client_kwargs(self):
            return dict(api_key=server.key, base_url=server.url + "/v1", max_retries=0,
                        http_client=httpx.Client(trust_env=False, follow_redirects=False))
        def generate_with_backoff(self, **kwargs):
            self.requests_sent += 1
            kwargs.update(settings)
            local.counts["requests"] += 1
            reply, latency = super().generate_with_backoff(**kwargs)
            local.counts["input_tokens"] += reply.usage.prompt_tokens
            local.counts["output_tokens"] += reply.usage.completion_tokens
            local.counts["length_limited"] += reply.choices[0].finish_reason == "length"
            local.counts["replies_with_reasoning"] += bool(
                getattr(reply.choices[0].message, "reasoning_content", None))
            return reply, latency

    def evaluate(pair):
        entry, truth = pair
        name = entry["id"]
        local.marker = "_" + name + "_"
        local.counts = Counter()
        handler = LocalHandler(server.model, settings["temperature"], "cordite", True)
        try:
            result, _ = handler.inference_multi_turn_FC(copy.deepcopy(entry), False, True)
            if len(result) != len(truth):
                return "turn_count"
            decoded = []
            for turn in result:
                steps = []
                for step in turn:
                    try:
                        actions = handler.decode_execute(step, has_tool_call_tag=False)
                    except (TypeError, AttributeError, ValueError):
                        continue
                    if not simulator.is_empty_execute_response(actions):
                        steps.append(actions)
                decoded.append(steps)
            verdict = multi_turn_checker(decoded, truth, entry, name.rsplit("_", 1)[0], "cordite")
            return "pass" if verdict["valid"] else "grader_failure"
        except Exception as error:
            return bfcl_failure(error, handler.requests_sent)
        finally:
            handler.client.close()
            for key in vars(simulator).copy():
                if key.endswith("_instance") and local.marker in key:
                    delattr(simulator, key)

    def measured(pair):
        return evaluate(pair), local.counts

    directory = PACKAGE_ROOT / "data"
    def read(path):
        return [json.loads(line) for line in path.read_text().splitlines() if line]
    results = Counter()
    from unittest.mock import patch
    with patch.object(simulator, "eval", dispatch, create=True):
        for category in categories:
            filename = f"BFCL_v4_multi_turn_{category}.json"
            entries = populate_test_cases_with_predefined_functions(read(directory / filename))
            gold = read(directory / "possible_answer" / filename)
            ids = {entry["id"] for entry in entries}
            truths = {entry["id"]: entry["ground_truth"] for entry in gold}
            check(len(entries) == len(gold) == len(ids) == 200 and ids == set(truths)
                  and ids == {f"multi_turn_{category}_{i}" for i in range(200)}
                  and all(set(e["involved_classes"]) <= allowed for e in entries), "Invalid BFCL split")
            if pilot:
                entries = bfcl_pilot(entries)
            elif server.args.bfcl_case is not None:
                selected = f"multi_turn_{category}_{server.args.bfcl_case}"
                entries = [e for e in entries if e["id"] == selected]
            scores = Counter()
            group_start = time.monotonic()
            with ThreadPoolExecutor(max_workers=4) as pool, open(os.devnull, "w") as quiet:
                for start in range(0, len(entries), 20):
                    pairs = [(e, truths[e["id"]]) for e in entries[start:start + 20]]
                    with contextlib.redirect_stdout(quiet):
                        outcomes = list(pool.map(measured, pairs))
                    for (entry, _), (outcome, counts) in zip(pairs, outcomes, strict=True):
                        totals.update(counts)
                        if isinstance(outcome, dict):
                            report(stage="bfcl_error", case=entry["id"], **outcome)
                            outcome = "error_" + outcome["code"]
                        scores[outcome] += 1
                        report(stage="bfcl_pilot_case" if pilot else "bfcl_case",
                               case=entry["id"], outcome=outcome, **counts)
                    report(stage="bfcl_progress", category=category, evaluated=sum(scores.values()),
                           outcomes=dict(scores))
            results.update(scores)
            report(stage="bfcl_group", category=category, rows=len(entries), passed=scores["pass"],
                   seconds=round(time.monotonic() - group_start, 2))
    scope = {}
    if server.args.bfcl_category:
        scope = dict(category=server.args.bfcl_category, case=server.args.bfcl_case)
    report(stage="bfcl_pilot" if pilot else "bfcl_diagnostic" if scope else "bfcl_multi_turn", **scope,
           rows=sum(results.values()), passed=results["pass"], outcomes=dict(results),
           seconds=round(time.monotonic() - started, 2), **totals)
    check(not any(key.startswith("error_") for key in results), "BFCL harness or request errors")
