"""Private synthetic smoke test. Run under scripts/guarded.sh."""
import base64
import concurrent.futures
import http.client
import io
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import tomllib

from PIL import Image

binary, config = sys.argv[1:3]
mib = int(sys.argv[3]) if len(sys.argv) > 3 else 128
hot = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
shard = "--shard-hot" in sys.argv[5:]
cfg = tomllib.loads(Path(config).read_text())
model = cfg.get("server", {}).get("name", "qwen4-35b-a3b")
key = secrets.token_hex()
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]


def call(route, body=None, status=200, auth=True):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        headers = {"Authorization": "Bearer " + key} if auth else {}
        c.request("GET" if body is None else "POST", route, json.dumps(body) if body is not None else None, headers)
        r = c.getresponse()
        data = r.read().decode()
        assert r.status == status, (route, r.status, status)
        if route == "/metrics":
            return data
        if status == 200 and body and body.get("stream"):
            return [json.loads(line[6:]) for line in data.splitlines() if line.startswith("data: ") and line[6:] != "[DONE]"]
        return json.loads(data)
    finally:
        c.close()


def report(phase):
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(":")[-1].lstrip("/")
    print("cgroup MiB", {k: int(n) // 1048576 for k, n in (line.split() for line in (group / "memory.stat").read_text().splitlines()) if k in ("anon", "file", "kernel")}, "events", (group / "memory.events").read_text().split())
    status = Path(f"/proc/{server.pid}/status").read_text()
    print(phase, "cache_mib", mib, {s.split(":")[0]: int(s.split()[1]) // 1024
          for s in status.splitlines() if s.startswith(("VmRSS:", "VmHWM:", "RssAnon:", "RssFile:", "VmLck:"))})
    subprocess.run(["nvidia-smi", "--query-gpu=index,temperature.gpu,memory.used,memory.free", "--format=csv,noheader"], check=True)
    subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], check=True)


def image(color, fmt):
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), color).save(buf, fmt)
    url = "data:image/" + fmt.lower() + ";base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def ask(text):
    return [{"role": "user", "content": text}]


def check_sampling():
    def generate(overrides, **mode):
        params = dict(max_new_tokens=48, seed=42, ignore_eos=True, **overrides)
        req = dict(text="Write a poem about stars and a lighthouse on the coast.",
                   cache_salt="", sampling_params=params, **mode)
        ids = call("/generate", req)["output_ids"]
        assert len(ids) == 48
        return ids

    thinking = dict(temperature=1., top_p=.95, top_k=20, min_p=0.,
                    presence_penalty=0., repetition_penalty=1.)
    direct = dict(thinking, temperature=.7, top_p=.8, presence_penalty=1.5)
    assert generate({}) == generate(thinking)
    assert generate({"enable_thinking": False}) == generate(direct)
    assert generate({"temperature": None}, enable_thinking=False) == generate(direct)
    greedy = dict(temperature=0, presence_penalty=0)
    assert generate(greedy, enable_thinking=False) == generate(dict(direct, **greedy))
    assert generate({"min_p": 1}) != generate(thinking)
    print("Mode defaults, nulls, explicit zeros and min-p passed")


def check_queue():
    def wait_for(running, queued):
        for _ in range(200):
            state = call("/server_info")
            if (state["active_requests"], state["waiting_requests"]) == (running, queued):
                return
            time.sleep(.025)
        raise AssertionError("Unexpected queue state")

    jobs = {}
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        try:
            for group in range(2):
                for i in range(8):
                    rid = f"capacity-{group}-{i}"
                    req = dict(text="Continue the story.", rid=rid, cache_salt="",
                               sampling_params=dict(seed=i, ignore_eos=True, max_new_tokens=1000000))
                    jobs[rid] = pool.submit(call, "/generate", req)
                wait_for(8, 8 * group)
            error = call("/generate", dict(text="queue test", stream=True), 429)
            assert error["error"]["type"] == "rate_limit_error"
            rid = "capacity-1-7"
            call("/abort_request", dict(rid=rid))
            assert jobs.pop(rid).result(timeout=5)["status"] == "cancelled"
            wait_for(8, 7)
            # Drop a stream before the first token while all slots are busy.
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                c.request("POST", "/generate", json.dumps(dict(text="Queued", stream=True)),
                          {"Authorization": "Bearer " + key})
                response = c.getresponse()
                assert response.status == 200
                wait_for(8, 8)
                response.close()
            finally:
                c.close()
            wait_for(8, 7)
        finally:
            for rid in reversed(jobs):
                call("/abort_request", dict(rid=rid))
            for job in jobs.values():
                assert job.result(timeout=10)["status"] == "cancelled"
    wait_for(0, 0)
    # A client waiting for one JSON response never receives token writes.
    # Its socket must still be checked while inference is running.
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        c.request("POST", "/generate", json.dumps(dict(text="Continue.",
                  sampling_params=dict(ignore_eos=True))), {"Authorization": "Bearer " + key})
        wait_for(1, 0)
    finally:
        c.close()
    wait_for(0, 0)
    print("Eight running, eight queued, HTTP 429, queued abort and socket disconnects passed")


def main():
    for i in range(900):
        if server.poll() is not None:
            raise RuntimeError("Startup failed")
        try:
            call("/health")
            break
        except OSError:
            time.sleep(.2)
    print("startup seconds", round(time.monotonic() - start, 2))
    report("ready")
    call("/health", status=401, auth=False)
    info = call("/server_info")
    assert info["engram_hot_mib"] == min(hot, info["engram_capacity_mib"])
    if shard:
        assert call("/server_info")["engram_hot_sharded"]
    assert call("/v1/models")["data"][-1]["id"] == model
    text = "A small cat 🐈"
    ids = call("/tokenize", {"text": text})["tokens"]
    assert call("/detokenize", {"tokens": ids})["text"] == text
    chat = "/v1/chat/completions"
    params = dict(model=model, temperature=0, max_tokens=32, reasoning_effort="off", presence_penalty=0)
    question = ask("What is the capital of France? One word.")
    body = dict(params, messages=question)
    reply = call(chat, body)
    assert "paris" in reply["choices"][0]["message"]["content"].lower()
    assert call("/v1/messages/count_tokens", body)["input_tokens"] == reply["usage"]["prompt_tokens"]
    for route, item in [(chat, body), ("/v1/messages", body), ("/v1/responses", dict(params, input=question)),
                        ("/v1/completions", dict(params, prompt="The capital of France is")),
                        ("/generate", dict(text="The capital of France is", sampling_params={"temperature": 0, "max_new_tokens": 12}))]:
        for stream in (True, False):
            result = call(route, dict(item, stream=stream))
            assert "paris" in json.dumps(result).lower(), (route, stream)
            final = result[-1] if stream else result
            if stream and route == "/v1/messages":
                final = next(e for e in result if e["type"] == "message_delta")
            if stream and route == "/v1/responses":
                final = final["response"]
            if stream and route in (chat, "/v1/completions"):
                assert final["choices"] == []
            usage = final["meta_info" if route == "/generate" else "usage"]
            assert usage["time_to_first_token"] > 0
            assert usage["prefill_tokens_per_second"] >= 0
            assert usage["decode_tokens_per_second"] == usage["completion_tokens_per_second"] >= 0
        if route in (chat, "/v1/completions"):
            no_usage = call(route, dict(item, stream=True, stream_options={"include_usage": False}))
            assert all("usage" not in e for e in no_usage)
        print(route, "stream and JSON passed")
    allow_any = cfg.get("server", {}).get("accept_any_model_name", True)
    assert info["accept_any_model_name"] == allow_any
    call(chat, dict(body, model="unknown-model"), 200 if allow_any else 400)
    call("/generate", {"input_ids": [-1]}, 400)
    check_sampling()
    for colors in [[("red", "PNG")], [("blue", "JPEG")], [("red", "WEBP"), ("blue", "PNG")]]:
        parts = [image(*pair) for pair in colors]
        parts.append({"type": "text", "text": "Name the solid color of each image in order. Only color names."})
        vision_body = dict(params, messages=ask(parts), cache_salt="image-fixture")
        reply = call(chat, vision_body)
        assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        if len(colors) == 1:
            again = call(chat, vision_body)
            assert again["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
            assert again["choices"] == reply["choices"]
        answer = reply["choices"][0]["message"]["content"].lower()
        print("image colors", colors, 'matched', [color in answer for color, _ in colors])
        assert all(color in answer for color, _ in colors)
    report("after images")
    schema = dict(type="object", properties={"city": {"enum": ["Paris", "Berlin"]}}, required=["city"], additionalProperties=False)
    fmt = dict(type="json_schema", json_schema=dict(name="answer", schema=schema))
    result = call(chat, dict(body, response_format=fmt))
    assert json.loads(result["choices"][0]["message"]["content"])["city"] in ("Paris", "Berlin")
    print("schema passed")
    tools = [dict(type="function", function=dict(name="get_weather", description="Look up the weather", parameters=schema))]
    reply = call(chat, dict(params, messages=ask("Use get_weather to check the weather in Paris."), tools=tools, max_tokens=96))
    msg = reply["choices"][0]["message"]
    print("tool call", reply["choices"][0]["finish_reason"])
    assert msg["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"city": "Paris"}
    repeat = dict(body, cache_salt="synthetic", messages=ask("Test. " * 64 + "Write a story."))
    call(chat, repeat)
    assert call(chat, repeat)["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    shared = dict(repeat)
    del shared["cache_salt"]
    auto = cfg.get("server", {}).get("prefix_cache", False)
    assert info["prefix_cache"] == auto
    first = call(chat, shared)
    second = call(chat, shared)
    assert (second["usage"]["prompt_tokens_details"]["cached_tokens"] > 0) == auto
    bypass = call(chat, dict(shared, cache_salt=""))
    assert bypass["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert first["choices"] == second["choices"] == bypass["choices"]
    print("automatic Chat prefix reuse", auto)
    def workload(i):
        value = dict(text="def fibonacci(n: int) -> int:\n    ", cache_salt=str(i),
                     sampling_params={"temperature": 1., "max_new_tokens": 96, "seed": 123 + i, "ignore_eos": True})
        return call("/generate", value)["meta_info"]["completion_tokens"]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        t0 = time.monotonic()
        total = sum(pool.map(workload, range(8)))
    print("eight request aggregate including prefill", round(total / (time.monotonic() - t0), 1))
    assert total == 768
    for explicit in (True, False):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        data = {"text": "Once upon a time", "stream": True, "rid": "cancel-test" + str(explicit),
                "sampling_params": {"ignore_eos": True, "max_new_tokens": 4096}}
        connection.request("POST", "/generate", json.dumps(data), {"x-api-key": key})
        response = connection.getresponse()
        assert response.status == 200 and response.readline().startswith(b"data:")
        if explicit:
            assert call("/abort_request", {"rid": data["rid"]})["status"] == "cancelled"
            assert b"cancelled" in response.read()
        response.close()
        connection.close()
        for _ in range(40):
            if call("/server_info")["active_requests"] == 0:
                break
            time.sleep(.05)
        else:
            raise AssertionError("Stuck after cancellation")
    metrics = call("/metrics")
    print(metrics)
    assert "cordite_cancelled_total 2" in metrics
    counters = {k: int(v) for k, v in (line.split() for line in metrics.splitlines())}
    assert counters["cordite_decode_tokens_total"] + counters["cordite_first_tokens_total"] == counters["cordite_generated_tokens_total"]
    assert counters["cordite_prefill_tokens_total"] > 0 and counters["cordite_decode_tokens_total"] > 0
    assert counters["cordite_engram_host_hits_total"] + counters["cordite_engram_host_misses_total"] > 0
    assert 0 < counters["cordite_mtp_accepted_tokens_total"] <= counters["cordite_mtp_proposed_tokens_total"]
    # An oversized allowance should use only the KV needed for a short prompt.
    tier = dict(input_ids=ids, sampling_params=dict(max_new_tokens=1048576, temperature=0,
                                                   stop_token_ids=list(range(248320))))
    long_info = call("/generate", tier)["meta_info"]
    assert long_info["completion_tokens"] == 1 and long_info["kv_storage"] == "bf16"
    assert "paris" in call(chat, body)["choices"][0]["message"]["content"].lower()
    info = call("/server_info")
    assert info["engram_hot_mib"] == min(hot, info["engram_capacity_mib"])
    if shard:
        assert call("/server_info")["engram_hot_sharded"]
    print("Million-token allowance, early stop and BF16 passed")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from baseline import WRITING, CODE
    for name, prompt in (("writing", WRITING[0]), ("code", CODE[0])):
        for trial in range(2):
            req = dict(text=prompt, sampling_params=dict(seed=42, temperature=1., top_k=20, top_p=.95,
                                                          ignore_eos=True, max_new_tokens=384))
            info = call("/generate", req)["meta_info"]
            print(name, trial, "tok/s", round(info["completion_tokens_per_second"], 2),
                  "ttft_ms", round(1000 * info["time_to_first_token"], 2))
    check_queue()
    report("after concurrency")
    assert "error" not in call("/health")


if __name__ == "__main__":
    start = time.monotonic()
    env = dict(os.environ, CORDITE_API_KEY=key)
    for name in ("BRAVE_SEARCH_KEY_FILE", "BRAVE_SEARCH_API_KEY", "NOTIFY_SOCKET"):
        env.pop(name, None)
    server = subprocess.Popen([binary, "serve", "--config", config, "--cache-mib", str(mib), "--bind", "127.0.0.1",
                               "--port", str(port), "--slots", "8", "--vision", "--long-kv", "--hot-mib", str(hot)] + (["--shard-hot"] if shard else []) + (["--warm"] if mib > 128 else []),
                              env=env)
    try:
        main()
    finally:
        if server.poll() is None:
            server.terminate()
        server.wait(timeout=40)
