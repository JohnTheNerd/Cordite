"""Serial, idle-gated checks against an existing loopback server. No model loading."""
import argparse
from collections import Counter
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import re
import secrets
import time

from release import check, report
from workloads import (check_client_call, colors, context_cases, fixture, query, read_tool_stream,
                       tool_label_fixture)

ARC_HASH = "18c49fd189c54486efafc617bcff900a8157c213a0cc5c25cda45a21e1a12e48"
CHAT = "/v1/chat/completions"


class ServiceUnavailable(Exception):
    """Stop the run on a service or admission failure."""


class Live:
    def __init__(self, port, quiet):
        self.port = port
        self.quiet = quiet
        self.overlaps = self.pauses = self.calls = self.rounds = 0
        self.model = self.info()["served_model_name"]
        check(self.get("/health")["status"] == "ok", "Unhealthy server")

    def request(self, path, body=None, stream_reader=read_tool_stream):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("CORDITE_API_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
        try:
            conn.request("GET" if body is None else "POST", path,
                         None if body is None else json.dumps(body), headers)
            response = conn.getresponse()
            if response.status != 200:
                raise ServiceUnavailable(f"HTTP {response.status} on {path}")
            if path == "/metrics":
                return {k: int(v) for k, v in (line.split() for line in response.read().decode().splitlines())}
            if body and body.get("stream"):
                return stream_reader(response)
            return json.loads(response.read())
        finally:
            conn.close()

    def get(self, path):
        return self.request(path)

    def info(self):
        return self.get("/server_info")

    def metrics(self):
        raw = self.get("/metrics")
        return {k: raw[f"cordite_{k}_total"] for k in (
            "requests", "mtp_rounds", "mtp_proposed_tokens", "mtp_accepted_tokens")}

    def idle(self):
        info = self.info()
        if info["served_model_name"] != self.model:
            raise ServiceUnavailable("Model changed")
        return info["kv_storage"] == "bf16" and not any(
            info[k + "_requests"] for k in ("active", "waiting", "paused"))

    def wait(self):
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if self.idle():
                start = self.metrics()
                time.sleep(self.quiet)
                if self.idle() and start["requests"] == self.metrics()["requests"]:
                    return start
            self.pauses += 1
            time.sleep(2)
        raise ServiceUnavailable("No idle window for ten minutes")

    def chat(self, messages, *, stream_reader=read_tool_stream, **settings):
        body = dict(model=self.model, reasoning_effort="xhigh", seed=42, max_tokens=1024,
                    cache_salt="", messages=messages)
        body.update(settings)
        check(all(t["type"] == "function" for t in body.get("tools", [])), "Client tools only")
        return self.measured(CHAT, body, stream_reader)

    def measured(self, path, body, stream_reader=read_tool_stream):
        before = self.wait()
        output = self.request(path, body, stream_reader)
        after = self.metrics()
        self.calls += 1
        self.delta = {k: after[k] - v for k, v in before.items()}
        if self.delta["requests"] != 1 or not self.idle():
            # Never attribute another user's counters to the fixture.
            self.overlaps += 1
            self.delta = None
            time.sleep(2)
        else:
            self.rounds += self.delta["mtp_rounds"]
        return output


def reasoning_stream(lines):
    thought, answer, usage, finished = [], [], None, False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            check(finished and usage, "Missing finish or usage")
            return "".join(thought), "".join(answer), usage
        event = json.loads(data)
        check("error" not in event, "Reasoning stream returned an error")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event["choices"]:
            delta = choice["delta"]
            check(not finished and not delta.get("tool_calls"), "Unexpected stream delta")
            thought.append(delta.get("reasoning_content") or "")
            answer.append(delta.get("content") or "")
            finished = choice.get("finish_reason") is not None
    raise RuntimeError("Missing stream terminator")


def split_reasoning(server, ids):
    # Only the dedicated token closes reasoning. Literal examples are text.
    check(248068 not in ids and ids.count(248069) <= 1, "Unexpected extra thinking controls")
    boundary = ids.index(248069) if 248069 in ids else len(ids)

    def decode(tokens):
        return server.request("/detokenize", dict(tokens=tokens))["text"] if tokens else ""

    return boundary, decode(ids[:boundary]), decode(ids[boundary + 1:])


def reasoning(server):
    old = "The question concerns the capital of France."
    forms = [{}, dict(reasoning_content=old), dict(reasoning=old),
             dict(reasoning_content=[dict(type="text", text=old)])]
    tools = [dict(type="function", function=dict(name=name, description="Look up public documents.",
                  parameters=dict(type="object", properties={field: dict(type="string")}, required=[field])))
             for name, field in (("search_web", "query"), ("fetch_url", "url"))]
    histories = [query("What is the capital of France?") +
                 [dict(role="assistant", content="Paris.", **fields)] + query("Thanks!") for fields in forms]
    prompts = [server.request("/tokenize", dict(messages=h, tools=tools, reasoning_effort="xhigh"))["tokens"]
               for h in histories]
    check(prompts[0] != prompts[1] == prompts[2] == prompts[3], "History replay mismatch")
    check(all(p[-1] == 248068 for p in prompts), "Missing Qwen thinking opener")
    for index, seed in [(0, 42), (0, 43), (0, 44), (0, 45), (1, 42), (2, 42), (3, 42)]:
        options = dict(seed=seed, max_tokens=96, cache_salt="", reasoning_effort="xhigh")
        raw = server.measured("/generate", dict(input_ids=prompts[index], **options))
        check(server.delta is not None, "Overlapping raw generation")
        thought, text, usage = server.chat(histories[index], tools=tools, stream=True,
                                           stream_reader=reasoning_stream, **options)
        check(server.delta is not None, "Overlapping chat generation")
        ids = raw["output_ids"]
        boundary, raw_thought, raw_answer = split_reasoning(server, ids)
        check(usage["completion_tokens_details"]["reasoning_tokens"] == boundary and
              (raw_thought, raw_answer) == (thought, text),
              "Raw output and streamed channels differ")
        report(stage="reasoning", history=index, seed=seed, reasoning_tokens=boundary,
               immediate_close=bool(ids and ids[0] == 248069), answer_chars=len(text))


def queue_history():
    """Synthetic coding session with a long, already-completed client read."""
    rng = random.Random(239)
    events = ["start", "commit", "restart", "scheduled", "read", "write", "sync"]
    statuses = ["ok", "pending", "done"]
    rows = "".join(f"{i:04}: {rng.choice(events)} worker={rng.randrange(9)} job={rng.randrange(10000)} "
                   f"at {rng.randrange(86400)} status={rng.choice(statuses)}\n" for i in range(2425))
    tools = [dict(type="function", function=dict(name=name, description=desc,
             parameters=dict(type="object", properties={field: dict(type="string")}, required=[field])))
             for name, field, desc in [("read", "path", "Read a source file"),
                                       ("grep", "query", "Search the project"),
                                       ("edit", "patch", "Apply a patch"),
                                       ("test", "name", "Test a module")]]
    call = dict(type="function", id="call_1", function=dict(name="read", arguments='{"path":"worker.log"}'))
    history = [
        dict(role="system", content="You are a coding agent working in a repository. Diagnose issues carefully. "
             "Propose minimal, tested changes. Use tools if needed."),
        dict(role="user", content="Read the worker log and the code below it. I need help with the job queue."),
        dict(role="assistant", content=None, reasoning_content="I should read the worker log.", tool_calls=[call]),
        dict(role="tool", tool_call_id="call_1", content="Worker events from staging:\n" + rows + "\nLog ends.\n"),
        dict(role="assistant", content="I have the worker events."),
        dict(role="user", content="Do not use tools. What is wrong with this queue? Please produce a tiny "
             "reproducer, a corrected version and two tests in Python.\nclass Queue:\n"
             "    def __init__(self, data=[]): self.data=data\n    def take(self): return self.data.pop(0)\n"
             "    def put(self,x): self.data.append(x)")]
    return history, tools


def repetition_stats(text):
    """Descriptive signals only. Code, quotes and ordinary planning can repeat."""
    lines = [line.lower().strip(" \t*:.!") for line in text.splitlines()]
    counts = Counter(line for line in lines if len(line) >= 4)
    cues = re.compile(r"\b(?:let(?:'s| me)|i(?:'ll| will| should| am going to)|now(?: i)?)\s+"
                      r"(?:just |now |finally )?(?:write|respond|answer|output|finish|draft|compose|finalize)\b"
                      r"|\bhere(?:'s| is) (?:my |the )?(?:answer|response)\b|\[(?:writing|response|answer|final)\]",
                      re.I)
    hits = [match.start() for match in cues.finditer(text)]
    left = peak = 0
    for right, start in enumerate(hits):
        while start - hits[left] >= 512:
            left += 1
        peak = max(peak, right - left + 1)
    return dict(max_line_count=max(counts.values(), default=0), repeated_lines=sum(counts.values()) - len(counts),
                writing_cues=len(hits), max_cues_in_512_chars=peak,
                repeated_cue_lines=sum(n - 1 for line, n in counts.items() if cues.search(line)))


def reasoning_depth(server):
    history, tools = queue_history()
    for effort in ("xhigh", "high"):
        options = dict(seed=131, max_tokens=8192, reasoning_effort=effort, cache_salt=secrets.token_hex(16))
        prompt = server.request("/tokenize", dict(messages=history, tools=tools, reasoning_effort=effort))["tokens"]
        check(prompt[-1] == 248068, "Missing thinking opener")
        raw = server.measured("/generate", dict(input_ids=prompt, **options))
        check(server.delta is not None and raw["meta_info"]["cached_tokens"] == 0, "Invalid cold run")
        ids = raw["output_ids"]
        boundary, thought, answer = split_reasoning(server, ids)
        report(stage="reasoning_depth", effort=effort, prompt=len(prompt), reasoning_tokens=boundary,
               closed=boundary < len(ids), answer_chars=len(answer), **repetition_stats(thought))
        streamed, final, usage = server.chat(history, tools=tools, stream=True, stream_reader=reasoning_stream,
                                              stream_options=dict(include_usage=True), **options)
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        check(server.delta is not None and 0 < cached <= len(prompt) == usage["prompt_tokens"],
              "Invalid cached run")
        check(usage["completion_tokens_details"]["reasoning_tokens"] == boundary and
              (streamed, final) == (thought, answer), "Cached stream differs from raw generation")
        report(stage="reasoning_depth_replay", effort=effort, cached=cached, matched=True)
        check(boundary < len(ids) and answer.strip(), "No completed reasoning block and visible answer")


def arc_cases(path):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == ARC_HASH, "Expected pinned ARC-Challenge rows")
    rows = json.loads(raw)["rows"]
    check([r["row_idx"] for r in rows] == list(range(100)), "Expected rows 0 to 99")
    for record in rows:
        row = record["row"]
        opts = row["choices"]
        labels = "ABCD"
        check(len(opts["label"]) == len(opts["text"]) == len(labels), "Unexpected ARC options")
        text = row["question"] + "\n" + "\n".join(f"{c}. {x}" for c, x in zip(labels, opts["text"]))
        yield text + "\nAnswer with just the letter of the correct option.", labels[opts["label"].index(row["answerKey"])]


def arc_grade(reply, expected):
    text = (reply["message"].get("content") or "").strip()
    if reply["finish_reason"] != "stop":
        return "incomplete", False
    if re.fullmatch("[ABCD]", text):
        return "bare", text == expected
    if re.fullmatch(r"\*\*[ABCD]\*\*", text):
        return "bold", text[2] == expected
    return "other", False


def arc(server, path):
    counts = Counter(correct=0, exact=0, incomplete=0, bare=0, bold=0, other=0)
    for n, (prompt, expected) in enumerate(arc_cases(path), 1):
        reply = server.chat(query(prompt), max_tokens=1536)["choices"][0]
        form, hit = arc_grade(reply, expected)
        counts[form] += 1
        if hit:
            counts["correct"] += 1
            counts["exact"] += form == "bare"
        if n % 10 == 0:
            report(stage="arc", cases=n, **counts)


def gsm8k(server, path):
    import pyarrow.parquet as pq

    digest = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Unexpected GSM8K test split")
    rows = pq.read_table(path).slice(0, 25).to_pylist()
    check(len(rows) == 25, "Missing GSM8K rows")
    counts = Counter(correct=0, exact=0, incomplete=0, wrong_number=0, other=0)
    for n, row in enumerate(rows, 1):
        expected = row["answer"].split("#### ")[-1].strip().replace(",", "")
        check(re.fullmatch(r"-?\d+", expected), "Unexpected GSM8K label")
        prompt = row["question"] + "\nAnswer with just the final integer, without units or commas."
        reply = server.chat(query(prompt), max_tokens=2048)["choices"][0]
        text = (reply["message"].get("content") or "").strip()
        if reply["finish_reason"] != "stop":
            counts["incomplete"] += 1
        elif text == expected or text == f"**{expected}**":
            counts["exact"] += text == expected
            counts["correct"] += 1
        elif re.fullmatch(r"-?\d+|\*\*-?\d+\*\*", text):
            counts["wrong_number"] += 1
        else:
            counts["other"] += 1
        if n % 5 == 0:
            report(stage="gsm8k", cases=n, **counts)


def answer(reply):
    choice = reply["choices"][0]
    check(choice["finish_reason"] == "stop", "Incomplete answer")
    return (choice["message"].get("content") or "").strip()


def replay(server, path):
    data = path.read_text().strip()
    rows = json.loads(data) if data.startswith("[") else [json.loads(line) for line in data.splitlines() if line]
    reference = {}
    for r in rows:
        if r.get("stage") == "context_sample":
            key = (r["prompt"], r["task"])
            if key in reference:
                check(reference[key]["digest"] == r["digest"], "Inconsistent reference")
            reference[key] = r
    check(all((length, task) in reference for length, task, _ in context_cases(server.model, 16384)),
          "Missing context_http reference")
    for length, kind, body in context_cases(server.model, max_length=16384):
        ref = reference[length, kind]
        reply = server.chat(**body)
        msg = reply["choices"][0]["message"]
        for tool in msg.get("tool_calls", []):
            tool.pop("id", None)
        digest = hashlib.sha256(json.dumps(msg, sort_keys=True).encode()).hexdigest()
        usage = reply["usage"]
        ok = (digest == ref["digest"] and usage["prompt_tokens"] == length
              and usage["completion_tokens"] == ref["generated"]
              and usage["prompt_tokens_details"]["cached_tokens"] == 0)
        counters = None if server.delta is None else all(
            server.delta[k] == ref[k] for k in ("mtp_rounds", "mtp_proposed_tokens", "mtp_accepted_tokens"))
        report(stage="replay", length=length, task=kind, matched=ok, counters=counters)
        yield ok and counters is True


def prefix(server):
    salt = secrets.token_hex(16)
    text = "This is a prefix replay fixture. " * 128 + "Reply OK."
    first, second = [server.chat(query(text), cache_salt=salt, max_tokens=512) for _ in range(2)]
    a, b = first["usage"], second["usage"]
    cached = b["prompt_tokens_details"]["cached_tokens"]
    check(a["prompt_tokens_details"]["cached_tokens"] == 0 and cached > 0
          and a["prompt_tokens"] == b["prompt_tokens"], "Prefix accounting mismatch")
    check(answer(first) and first["choices"] == second["choices"], "Cached output changed")
    report(stage="prefix", cached=cached, prompt=b["prompt_tokens"])


def vision(server, fmt, left, right):
    url = f"data:image/{fmt.lower()};base64," + fixture(fmt, left, right)
    parts = [dict(type="image_url", image_url=dict(url=url)),
             dict(type="text", text="Name the two colors from left to right. Only color names.")]
    colors(answer(server.chat(query(parts))), (left, right))


def tool(server, name, prompt, seed):
    calls = server.chat(query(prompt), tools=tool_label_fixture()["tools"], seed=seed, stream=True,
                        stream_options=dict(include_usage=True), max_tokens=1400)
    values = [check_client_call(c, name) for c in calls]
    if name == "fetch_url":
        expected = re.findall(r"https://example\.\w+/", prompt)
        check(sorted(values) == sorted(expected), "Wrong or duplicate URL")
    else:
        check(any("moon" in value.lower() for value in values), "Wrong query topic")
    report(stage="stream", name=name, calls=len(calls))


def followup(server, name, venue):
    request = query(("Use fetch_url to read https://example.org/schedule." if name == "fetch_url" else
                     "Use search_web to find the Larkspur Kite Fair schedule.")
                    + " What is the venue for the Larkspur Kite Fair? Return only its name.")
    tools = tool_label_fixture()["tools"]
    turn = server.chat(request, tools=tools)["choices"][0]["message"]
    calls = turn.get("tool_calls", [])
    check(len(calls) == 1, "Expected one client function")
    check_client_call(calls[0], name)
    mock = dict(role="tool", tool_call_id=calls[0]["id"],
                content=f"Larkspur Kite Fair schedule. Venue is {venue}.")
    text = answer(server.chat(request + [turn, mock], tools=tools))
    check(text.strip("*. ") == venue, "Unexpected mock result")


def retrieval(server, target, percent, value):
    # Vary the answer independently of the location. The distractors include
    # the same field name, and the question contains no candidate values.
    line = "Record 177 contains a small yellow book and a blue wooden chair.\n"
    def render(n):
        i = n * percent // 100
        return query("Read the inventory.\n" + line * i + f"Record 829 has code {value}.\n"
                     + line * (n - i) + "What is the code of record 829? Return the code only.")
    n = target // 15
    for _ in range(2):
        msgs = render(n)
        server.wait()
        count = server.request("/v1/messages/count_tokens", dict(
            model=server.model, messages=msgs, reasoning_effort="xhigh"))["input_tokens"]
        if abs(count - target) <= 32:
            break
        n = round(n * target / count)
    check(abs(count - target) <= 64, "Unexpected retrieval size")
    reply = server.chat(msgs)
    usage = reply["usage"]
    check(abs(usage["prompt_tokens"] - target) <= 64 and not usage["prompt_tokens_details"]["cached_tokens"],
          "Unexpected retrieval extent")
    report(stage="retrieval", tokens=usage["prompt_tokens"], percent=percent)
    check(answer(reply).strip("`*. ") == value, "Wrong record")


def fixtures():
    yield "prefix", prefix, ()
    for fmt in ("PNG", "JPEG", "WEBP"):
        for a, b in (("red", "blue"), ("blue", "red")):
            yield "vision", vision, (fmt, a, b)
    cases = [("fetch_url", "Use fetch_url to read https://example.org/ and summarize the page."),
             ("search_web", "Search the internet for the first moon landing."),
             ("fetch_url", tool_label_fixture()["messages"][0]["content"])]
    for seed in (254, 258, 262):
        for i, (name, prompt) in enumerate(cases):
            yield "stream", tool, (name, prompt, seed + i)
    for name, venue in (("fetch_url", "Juniper Hall"), ("search_web", "Marigold Park")):
        yield "followup", followup, (name, venue)
    for j, size in enumerate((8192, 16384, 32768)):
        for i, position in enumerate((10, 50, 90)):
            yield "retrieval", retrieval, (size, position, f"X{4817 + j * 149 + i * 67}K")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--quiet", type=float, default=.5)
    parser.add_argument("--arc", type=Path)
    parser.add_argument("--gsm8k", type=Path)
    parser.add_argument("--fixtures", action="store_true")
    parser.add_argument("--reasoning", action="store_true")
    parser.add_argument("--reasoning-depth", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    check(args.arc or args.gsm8k or args.reference or args.fixtures or args.reasoning or args.reasoning_depth,
          "Select at least one suite")
    check(.2 <= args.quiet <= 60, "Invalid quiet period")
    server = Live(args.port, args.quiet)
    failures = 0
    if args.reasoning:
        reasoning(server)
    if args.reasoning_depth:
        reasoning_depth(server)
    if args.arc:
        arc(server, args.arc)
    if args.gsm8k:
        gsm8k(server, args.gsm8k)
    if args.reference:
        failures += sum(not ok for ok in replay(server, args.reference))
    if args.fixtures:
        for index, (suite, run, params) in enumerate(fixtures()):
            try:
                run(server, *params)
            except (RuntimeError, KeyError, ValueError, TypeError, IndexError) as exc:
                failures += 1
                report(stage="case", suite=suite, case=index, passed=False, error=type(exc).__name__)
            else:
                report(stage="case", suite=suite, case=index, passed=True)
    report(stage="summary", requests=server.calls, pauses=server.pauses,
           overlaps=server.overlaps, isolated_mtp_rounds=server.rounds, regression_failures=failures)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
