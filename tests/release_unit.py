"""CPU-only release harness checks."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from numerical import VOCAB, aggregate, compare, compare_sglang, fixture, sglang_request
from hard import choice_metrics, external_scores, paired_result
from quality import compare_layers, evaluate_layers, questions, read_samples, tail_inputs, validate_samples
from million import summarize as summarize_million
from workloads import (LABEL_CONTINUATION, bfcl_failure, bfcl_method, bfcl_pilot, bfcl_settings,
                       check_client_call, colors, historical, solo_http, context_http,
                       read_tool_stream, retrieval_fixture, tool_inference_strict, tool_label_fixture,
                       tool_numerics)
from release import main, throughput
from concurrency import decode_widths, overlap, percentile, summarize


class ReleaseChecks(unittest.TestCase):
    @patch("live_throughput.report")
    @patch("live_throughput.stream")
    @patch("live_throughput.counters")
    def test_live_burst_rejects_other_traffic(self, counters, stream, report):
        from live_throughput import PROFILE, run
        profile = dict.fromkeys(PROFILE, 0)
        profile["max_running_requests"] = 8
        live = SimpleNamespace(info=lambda: profile, idle=lambda: True, quiet=0)
        previous = dict(requests=3, finished_requests=3, prefix_cache_bypasses=3, decode_tokens=765,
                        rejected=0, cancelled=0, errors=0)
        changed = dict(previous, requests=4)
        counters.side_effect = [previous, changed]
        with self.assertRaisesRegex(RuntimeError, "before burst"):
            run(live, widths=True)
        stream.assert_not_called()
        counters.side_effect = [previous, previous, dict(changed, requests=5)]
        with self.assertRaisesRegex(RuntimeError, "during burst"):
            run(live, widths=True)
        stream.assert_called_once()
        self.assertEqual([row.kwargs["stage"] for row in report.call_args_list], ["profile", "profile"])

    def test_live_speed_rejects_shared_and_cached_samples(self):
        from live_speed import measure
        from workloads import context_cases
        body = next(context_cases("fixture", 1024))[2]
        result = {"usage": {"prompt_tokens": 1024, "completion_tokens": 10,
                            "prompt_tokens_details": {"cached_tokens": 0},
                            "completion_tokens_details": {"reasoning_tokens": 8},
                            "prefill_tokens_per_second": 9000, "decode_tokens_per_second": 200,
                            "time_to_first_token": 0.12},
                  "choices": [{"finish_reason": "stop", "message": {"content": "fixture"}}]}
        live = SimpleNamespace(wait=lambda: dict(requests=7, mtp_rounds=2), idle=lambda: True,
                               metrics=lambda: dict(requests=9, mtp_rounds=5),
                               request=lambda route, fields: result)
        self.assertIsNone(measure(live, body, "writing"))
        live.metrics = lambda: dict(requests=8, mtp_rounds=5)
        live.idle = lambda: False
        self.assertIsNone(measure(live, body, "writing"))
        live.idle = lambda: True
        row = measure(live, body, "writing")
        self.assertEqual((row["mtp_rounds"], row["reasoning"], row["answer"]), (3, 8, True))
        self.assertNotIn("fixture", json.dumps(row))
        result["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
        with self.assertRaisesRegex(RuntimeError, "prefix reuse"):
            measure(live, body, "writing")
        with self.assertRaisesRegex(RuntimeError, "client-defined"):
            measure(live, dict(body, tools=[{"type": "web_search"}]), "writing")

    @patch("live_accuracy.report")
    def test_live_replay(self, report):
        import hashlib
        from live_accuracy import replay
        from workloads import context_cases

        class Client:
            model = "fixture"
            delta = dict(mtp_rounds=4, mtp_proposed_tokens=16, mtp_accepted_tokens=13)

            def __init__(self):
                self.lengths = iter([1024] * 3 + [8192] * 3 + [16384] * 3)

            def chat(self, **body):
                self.last = body
                return dict(choices=[dict(message=dict(tool_calls=[dict(id="new")]))],
                            usage=dict(prompt_tokens=next(self.lengths), completion_tokens=18,
                                       prompt_tokens_details=dict(cached_tokens=0)))

        digest = hashlib.sha256(json.dumps(dict(tool_calls=[{}])).encode()).hexdigest()
        rows = [dict(stage="context_sample", prompt=n, task=task, digest=digest,
                     generated=18, **Client.delta) for n, task, _ in context_cases("fixture", 16384)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(list(replay(Client(), path)), [True] * 9)
            rows[0]["digest"] = "different"
            rows[1]["mtp_accepted_tokens"] = 10
            path.write_text(json.dumps(rows))
            self.assertEqual(list(replay(Client(), path)), [False, False] + [True] * 7)
            path.write_text(json.dumps(rows[:-1]))
            with self.assertRaises(RuntimeError):
                list(replay(Client(), path))

    def test_live_grading(self):
        from live_accuracy import arc_grade

        def grade(s, reason="stop"):
            return arc_grade({"message": {"content": s}, "finish_reason": reason}, "C")

        self.assertEqual(grade(" C "), ("bare", True))
        self.assertEqual(grade("**C**"), ("bold", True))
        self.assertEqual(grade("**D**"), ("bold", False))
        self.assertEqual(grade("C", "length"), ("incomplete", False))
        for text in ("C or D", "**C**\n\nExplanation", "C.", None, "*C**"):
            self.assertEqual(grade(text), ("other", False))

    def test_reasoning_stream(self):
        from live_accuracy import reasoning_stream
        def event(delta, stop=None):
            return b"data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": stop}]}).encode()
        tail = [event({}, "stop"), b'data: {"choices":[],"usage":{"completion_tokens":5}}', b"data: [DONE]"]
        lines = [event({"reasoning_content": "one "}), event({"reasoning_content": "two"}),
                 event({"content": "answer"})] + tail
        self.assertEqual(reasoning_stream(lines), ("one two", "answer", {"completion_tokens": 5}))
        self.assertEqual(reasoning_stream(lines[2:])[0], "")
        for broken in (lines[:-1], lines[:-2] + tail[-1:], [event({"tool_calls": [{}]})] + tail):
            with self.assertRaises(RuntimeError):
                reasoning_stream(broken)

    def test_reasoning_boundary(self):
        from live_accuracy import split_reasoning
        server = SimpleNamespace(request=lambda path, body: {"text": "".join(map(chr, body["tokens"]))})
        literal = list(map(ord, "</think>"))
        self.assertEqual(split_reasoning(server, literal + [248069, 90]), (8, "</think>", "Z"))
        self.assertEqual(split_reasoning(server, [248069, 90]), (0, "", "Z"))
        self.assertEqual(split_reasoning(server, [65]), (1, "A", ""))
        for ids in ([248068], [248069, 248069]):
            with self.assertRaises(RuntimeError):
                split_reasoning(server, ids)

    def test_reasoning_depth_counters(self):
        from live_accuracy import repetition_stats
        self.assertFalse(any(repetition_stats("").values()))
        sample = "Let me write.\n[Writing]\nLet me write!\n" + "x" * 512 + "\nNow answer."
        self.assertEqual(repetition_stats(sample), dict(max_line_count=2, repeated_lines=1,
                         writing_cues=4, max_cues_in_512_chars=3, repeated_cue_lines=1))
        code = repetition_stats("return item\nreturn item")
        self.assertEqual((code["repeated_lines"], code["writing_cues"]), (1, 0))

    @patch("live_accuracy.time.sleep")
    def test_live_gate(self, sleep):
        from live_accuracy import Live
        from unittest.mock import Mock

        server = Live.__new__(Live)
        server.model = "fixture"
        server.quiet = .5
        server.pauses = server.calls = server.overlaps = server.rounds = 0
        idle = dict(served_model_name="fixture", active_requests=0, paused_requests=0,
                    waiting_requests=0, kv_storage="bf16")
        server.info = Mock(side_effect=[dict(idle, active_requests=1), dict(idle, paused_requests=1),
                                        dict(idle, waiting_requests=1), dict(idle, kv_storage="fp8_e5m2")]
                           + [idle] * 4)
        server.metrics = Mock(side_effect=[dict(requests=n, mtp_rounds=n * 7) for n in (2, 3, 3, 3, 5)])
        server.request = Mock(return_value={"choices": []})
        server.chat([dict(role="user", content="fixture")])
        self.assertEqual(server.pauses, 5)
        self.assertEqual((server.calls, server.overlaps, server.rounds), (1, 1, 0))
        self.assertIsNone(server.delta)
        server.request.assert_called_once()
        self.assertEqual(server.request.call_args.args[1]["cache_salt"], "")
        with self.assertRaises(RuntimeError):
            server.chat([], tools=[{"type": "web_search"}])
        server.request.assert_called_once()

    def test_stage_attribution(self):
        import runpy
        import sqlite3

        stats = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/decode_stats.py"))
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE NVTX_EVENTS(start, end, text, textId);
            CREATE TABLE StringIds(id, value);
            INSERT INTO StringIds VALUES(0,'local_top'), (1,'planes_mv'), (2,'draft_input');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(deviceId, start, end, shortName, gridX);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(deviceId, start, end);
        """)
        with self.assertRaises(ValueError):
            stats["stages"](db)
        t = 0
        for n in (1024, 8192, 16384, 65536, 261120):
            for name in ["draft/1"] * 30 + [f"verify/{i}" for i in range(2, 6)] * 3:
                db.execute("INSERT INTO NVTX_EVENTS VALUES(?,?,?,NULL)", (t, t + 100, f"probe/{n}/{name}"))
                for d in (0, 1):
                    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?)", [
                        (d, t + 10 + 5 * d, t + 30, 1, 31040),
                        (d, t + 30, t + 60, 0, 100),
                        (d, t + 70, t + 80, 2, 512)])
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(0,?,?)", (t + 20, t + 50))
                t += 100
        sample = stats["stages"](db)["probe/1024/verify/2"]
        self.assertEqual(sample["single_busy"], .000005)
        self.assertEqual(sample["both_busy"], .000055)
        self.assertEqual(sample["neither_busy"], .000010)
        self.assertEqual(sample["gpu0/vocab"], .000020)
        self.assertEqual(sample["mean/draft_repair"], .000010)
        db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE shortName=0")
        with self.assertRaises(ValueError):
            stats["stages"](db)

    @patch("workloads.report")
    def test_context_http(self, report):
        requests = []

        class Server:
            model = "fixture"

            def metrics(self):
                return {f"cordite_{k}_total": len(requests) * v for k, v in dict(
                    requests=1, errors=0, mtp_rounds=9, mtp_proposed_tokens=30, mtp_accepted_tokens=20).items()}

            def call(self, route, body, timeout):
                n = (1024, 8192, 16384, 65536, 261120)[len(requests) // 3]
                requests.append(body)
                msg = {"content": "fixture"}
                if "tools" in body:
                    msg["tool_calls"] = [dict(id=str(n), function=dict(name="lookup_bin", arguments='{"number":42}'))]
                return dict(choices=[dict(message=msg)], usage=dict(
                    prompt_tokens=n, completion_tokens=30, prompt_tokens_details=dict(cached_tokens=0),
                    decode_tokens_per_second=250, prefill_tokens_per_second=9200))

        context_http(Server())
        self.assertEqual(report.call_count, 15)
        self.assertEqual(len({c.kwargs["digest"] for c in report.call_args_list if c.kwargs["task"] == "tools"}), 1)
        self.assertTrue(all(b["reasoning_effort"] == "xhigh" and b["cache_salt"] == "" for b in requests))
        self.assertEqual(sum("tools" in b for b in requests), 5)

    @patch("ram_speed.report")
    @patch("ram_speed.subprocess.check_output", return_value=b"source material")
    def test_ram_speed(self, decode, report):
        import ram_speed

        class Server:
            model = "fixture"
            args = SimpleNamespace(binary="cordite", config="test.toml")
            count = 0

            def metrics(self):
                return {f"cordite_{k}_total": self.count * v for k, v in dict(
                    requests=1, errors=0, mtp_rounds=9, mtp_proposed_tokens=30, mtp_accepted_tokens=20,
                    engram_host_hits=100, engram_host_misses=1, engram_hot_hits=0, engram_upload_rows=0,
                    engram_prefill_reads=8, engram_uring_reads=8,
                    engram_staged_tokens=32, engram_reused_rows=2, engram_early_rows=8).items()}

            def call(self, route, body, timeout):
                self.count += 1
                (self.process_path / "io").write_text(f"read_bytes: {self.count * 4096}\n")
                self.validate(body)
                n = 12330 if self.count <= 18 else (1024, 8192, 16384, 65536, 261120)[(self.count - 19) % 15 // 3]
                if body["cache_salt"]:
                    n = (8192, 8192, 16384)[self.count - 28]
                msg = {"content": "fixture"}
                if "tools" in body:
                    msg["tool_calls"] = [dict(id=str(self.count), function=dict(
                        name="lookup_bin", arguments='{"number":42}'))]
                return dict(choices=[dict(message=msg)], usage=dict(
                    prompt_tokens=n, completion_tokens=30,
                    prompt_tokens_details=dict(cached_tokens=8192 if body["cache_salt"] and self.count == 29 else 0),
                    time_to_first_token=n / 9200, decode_tokens_per_second=250, prefill_tokens_per_second=9200))

        server = Server()
        server.validate = lambda b: self.assertEqual((b["cache_salt"], b["seed"], b["reasoning_effort"]),
                                                     ("", 42, "xhigh"))
        with tempfile.TemporaryDirectory() as tmp:
            server.process_path = Path(tmp)
            (Path(tmp) / "io").write_text("read_bytes: 0\n")
            data = Path(tmp) / "blocks.json"
            data.write_text(json.dumps([[domain, i, [i] * 256, [i] * 256, []]
                                        for domain in ("wiki", "c4", "python") for i in range(72)]))
            ram_speed.run(server, data)
            server.count = 0
            salts = []
            server.validate = lambda body: salts.append(body["cache_salt"])
            with patch("ram_speed.report") as short:
                ram_speed.prefill_reads(server, data)
            self.assertEqual(salts[:27], [""] * 27)
            self.assertTrue(salts[27] and salts[27:] == [salts[27]] * 3)
            checks = [r.kwargs for r in short.call_args_list]
            self.assertEqual([r["reused"] for r in checks if r["stage"] == "cached"], [0, 8192, 0])
            self.assertEqual([r["uring"] for r in checks if "uring" in r], [72, 144])
            self.assertEqual([r["staged_tokens"] for r in checks if "staged_tokens" in r], [288, 576])
            self.assertEqual([r["reused_rows"] for r in checks if "reused_rows" in r], [18, 36])
            self.assertEqual([r["early_rows"] for r in checks if "early_rows" in r], [72, 144])
            self.assertEqual(sum(r["stage"] == "sample" for r in checks), 27)
        self.assertEqual(decode.call_count, 18)
        self.assertEqual(report.call_count, 63)
        rows = [call.kwargs for call in report.call_args_list]
        self.assertEqual([r["kind"] for r in rows], ["fresh"] * 9 + ["repeat"] * 9 + ["context"] * 45)
        self.assertTrue(all(r["read_bytes"] == 4096 and r["engram_host_hits"] == 100 for r in rows))
        self.assertEqual(len({r["digest"] for r in rows if r["task"] == "tools"}), 1)

    @patch("workloads.report")
    def test_solo_http(self, report):
        requests = []

        class Server:
            model = "fixture"

            def metrics(self):
                n = len(requests)
                return {f"cordite_{key}_total": value for key, value in dict(
                    requests=n, errors=0, mtp_rounds=n * 40, mtp_proposed_tokens=n * 160,
                    mtp_accepted_tokens=n * 146).items()}

            def call(self, route, body):
                index = len(requests)
                requests.append((route, body))
                usage = dict(prompt_tokens=(1024, 8192, 16384)[index // 7], completion_tokens=192,
                             prompt_tokens_details={"cached_tokens": 0},
                             decode_tokens_per_second=0 if index % 7 == 0 else 320,
                             prefill_tokens_per_second=11000)
                return dict(usage=usage, choices=[dict(message={"content": "fixture reply"})])

        solo_http(Server())
        self.assertEqual(len(requests), 21)
        self.assertEqual([body["seed"] for _, body in requests], [42, 42, 43, 44, 45, 46, 47] * 3)
        for route, body in requests:
            self.assertEqual(route, "/v1/chat/completions")
            self.assertEqual(body["reasoning_effort"], "xhigh")
            self.assertEqual(body["cache_salt"], "")
            self.assertTrue({"temperature", "top_p", "top_k"}.isdisjoint(body))
        medians = [call.kwargs for call in report.call_args_list if call.kwargs["stage"] == "solo_median"]
        self.assertEqual([r["decode"] for r in medians], [320] * 3)
        self.assertNotIn("fixture reply", str(report.call_args_list))

    @patch("workloads.tool_inference")
    def test_strict_tools_control(self, run):
        baseline = tool_label_fixture()
        tool_inference_strict(None)
        strict = run.call_args.args[1]
        self.assertEqual(strict["messages"], baseline["messages"])
        self.assertEqual(tool_label_fixture(), baseline)
        for tool, original in zip(strict["tools"], baseline["tools"], strict=True):
            fn = tool["function"]
            self.assertNotIn("strict", original["function"])
            self.assertIs(fn["strict"], True)
            schema = fn["parameters"]
            self.assertIs(schema["additionalProperties"], False)
            self.assertEqual(set(schema["required"]), set(schema["properties"]))
            if "count" in schema["properties"]:
                self.assertEqual(schema["properties"]["count"], {"type": ["integer", "null"]})

    def test_bfcl_pilot(self):
        cases = [dict(id=f"multi_turn_base_{i}") for i in range(200)]
        picked = bfcl_pilot(cases)
        self.assertEqual(picked, bfcl_pilot(reversed(cases)))
        self.assertEqual([int(c["id"].split("_")[-1]) for c in picked],
                         [147, 42, 121, 179, 43, 15, 161, 191, 168, 177])
        self.assertEqual(len(cases), 200)
        self.assertEqual(bfcl_settings("off"), {
            "temperature": .7, "top_p": .8, "presence_penalty": 1.5, "frequency_penalty": 0,
            "max_tokens": 768, "extra_body": {"reasoning_effort": "off", "top_k": 20,
                                             "min_p": 0., "repetition_penalty": 1.},
        })
        for effort in ("low", "high", "xhigh"):
            self.assertEqual(bfcl_settings(effort), {
                "temperature": 1., "top_p": .95, "presence_penalty": 0, "frequency_penalty": 0,
                "max_tokens": 8192, "extra_body": {"reasoning_effort": effort, "top_k": 20,
                                                  "min_p": 0., "repetition_penalty": 1.},
            })
        self.assertEqual(bfcl_settings(), bfcl_settings("xhigh"))
        self.assertEqual(bfcl_settings("off", 4096)["max_tokens"], 4096)

    def test_bfcl_failure(self):
        error = RuntimeError("private response")
        error.status_code = 400
        error.code = "tool_truncated"
        self.assertEqual(bfcl_failure(error, 3), dict(request=3, status=400, code="tool_truncated"))
        error.status_code = "private status"
        for code in ("private code", {"message": "private arguments"}, None):
            error.code = code
            self.assertEqual(bfcl_failure(error, 1), dict(request=1, status=None, code="RuntimeError"))

    def test_bfcl_dispatch(self):
        class Mock:
            def add(self, x, y):
                return x + y
        instances = {"episode": Mock()}
        self.assertEqual(bfcl_method("episode.add(2, y=4)", instances), 6)
        for value in ("add(1,2)", "episode.__init__()", "episode.add(1, episode.add(2,3))",
                      "other.add(1,2)", "episode.add(**{})", "episode.add(1,2); pass"):
            with self.assertRaises((KeyError, ValueError, SyntaxError, RuntimeError)):
                bfcl_method(value, instances)

    def test_external_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "logits.bin"
            scores = np.arange(2 * VOCAB, dtype="<f4").reshape(2, VOCAB)
            scores.tofile(path)
            paths = [("other", path)]
            path.with_suffix(".bin.sha256").write_text("abc\n")
            np.testing.assert_array_equal(external_scores(paths, "abc", 2)["other"], scores)
            for inputs, digest, count in [(paths, "def", 2), (paths, "abc", 1), (paths * 2, "abc", 2)]:
                with self.assertRaises(RuntimeError):
                    external_scores(inputs, digest, count)

    def test_paired_suite(self):
        scores = np.array([[2., 1., 30.], [1., 2., 3.], [4., 4., 0.]])
        labels = np.array([0, 1, 1])
        pred, stats = choice_metrics(scores, np.array([33, 22, 11]), np.array([11, 22, 33]),
                                     labels, np.array([2, 3, 3]))
        self.assertEqual(pred.tolist(), [0, 2, 0])
        self.assertEqual((stats["correct"], stats["greedy_hits"], stats["outside_choices"]), (1, 1, 1))
        result = paired_result(labels, np.array([1, 1, 2]), pred)
        self.assertEqual((result["flips"], result["gained"], result["lost"]), (3, 1, 1))
        with self.assertRaises(RuntimeError):
            choice_metrics(scores, labels, np.arange(3), labels, np.array([2, 1, 3]))

    def test_tail_histories(self):
        def encode(text):
            return list(range(256)) if text.startswith("Entry ") else [256 + len(text)]

        def render(requests):
            return [[1] * (820 if r["tools"] else 4) + encode(r["messages"][0]["content"]) + [2]
                    for r in requests]

        cases = tail_inputs(render, encode, ["tool"])
        self.assertEqual({n % 64 for _, _, n in cases}, set(range(32, 64)))
        self.assertEqual(len(cases), 32)
        for group, ids, prefix in cases:
            self.assertEqual(prefix, len(ids))
            self.assertEqual(group, "tail_plain" if prefix < 64 else "tail_tool")
            self.assertIn(2, ids[-2:])

    @patch("quality.report")
    @patch("quality.subprocess.check_output")
    @patch("quality.Path.read_text", return_value='model="qat"\nengrams="original"')
    def test_full_model_alignment(self, config, driver, report):
        cases = [("wide_1024", [8, 9], 1), ("plain", [3], 1), ("wide_1024", [8, 9], 2)]
        args = SimpleNamespace(layer_driver="driver", config="unused", model_forward=True,
                               batch_tokens=32768, qat_only=False)
        calls = []

        def model(path, original, prompts, packed, *, batch_tokens, fp8_engrams):
            self.assertFalse(fp8_engrams)
            calls.append((path, original, prompts, packed, batch_tokens))
            return read_samples(driver.return_value[:2 * len(record)], 2)

        def sample(token):
            layer = np.full(8192, 0x3f80, dtype="<u2").tobytes() + np.arange(8, dtype="<i4").tobytes()
            logits = np.zeros(VOCAB, dtype="<f4")
            logits[token] = 5
            return layer * 40 + logits.tobytes()

        record = sample(7)
        driver.return_value = record + sample(5) + record
        modules = {"hf_reference": SimpleNamespace(forward=None, model_forward=model),
                   "torch": SimpleNamespace(__version__="test"),
                   "transformers": SimpleNamespace(__version__="test")}
        with patch.dict("sys.modules", modules):
            evaluate_layers(args, cases)
            self.assertEqual(calls, [(p, "original", [[8, 9], [3]], packed, 32768)
                                     for p, packed in (("qat", True), ("original", False))])
            splits = [c.kwargs for c in report.call_args_list if c.kwargs["stage"] == "partition"]
            self.assertEqual([(s["first_index"], s["index"]) for s in splits], [(0, 2), (0, 2)])
            driver.return_value = record + sample(5) + sample(6)
            with self.assertRaisesRegex(RuntimeError, "same-checkpoint"):
                evaluate_layers(args, cases)

    @patch("workloads.report")
    def test_pinned_tool_history(self, report):
        # A new generation can move the label away from the failing split.
        # Require the fixed history even if every fresh prediction agrees.
        class Server:
            broken = None

            def call(self, route, body):
                if route == "/tokenize":
                    text = body.get("text")
                    return {"tokens": [1] * 848 if not text else
                            [2] * 52 if text == LABEL_CONTINUATION else [3] * 36}
                if route == "/detokenize":
                    return {"text": "<parameter=__labels__>\n"}
                self.assert_raw(route, body)
                n = len(body["input_ids"])
                if n == 848:
                    return {"output_ids": [3] * 36 + [4754]}
                count = body["sampling_params"]["max_new_tokens"] - 1
                trial = [2 if n >= 892 else 3] * count + [4754]
                if n == 896 and self.broken is not None:
                    trial[self.broken] = 1143
                return {"output_ids": trial}

            def assert_raw(self, route, body):
                if route != "/generate" or body["cache_salt"] != "":
                    raise AssertionError("Expected raw cache bypass")

        server = Server()
        tool_numerics(server)
        self.assertEqual(report.call_args_list[0].kwargs["greedy_token_ids"], [4754] * 9)
        for index in (0, -1):
            server.broken = index
            with self.assertRaisesRegex(RuntimeError, "Raw label history"):
                tool_numerics(server)

    @patch("quality.report")
    def test_layer_alignment(self, report):
        # Construct the driver wire format independently of its NumPy reader.
        record = bytearray()
        for i in range(40):
            record.extend(np.full(8192, 0x3f80 if i % 2 else 0xc000, dtype="<u2").tobytes())
            record.extend(np.arange(i, i + 8, dtype="<i4").tobytes())
        logits = np.zeros(VOCAB, dtype="<f4")
        logits[1234] = 5
        record.extend(logits.tobytes())
        ref = read_samples(record, 1)
        validate_samples(ref, 1)
        self.assertEqual(ref[0][0, :2, 0].tolist(), [-2., 1.])
        self.assertEqual(ref[1][0, 39].tolist(), list(range(39, 47)))
        self.assertEqual(ref[2].argmax(), 1234)
        with self.assertRaises(RuntimeError):
            read_samples(record[:-1], 1)
        altered = tuple(x.copy() for x in ref)
        altered[1][:] = ref[1][:, :, ::-1]
        altered[0][0, 17, 10] += 1
        altered[2][0, 3000] = 10
        changed = compare_layers("test", ref, altered, [("synthetic", [0], 1)])
        self.assertEqual(changed, 1)
        metrics = report.call_args_list[0].kwargs
        self.assertEqual(metrics["first_changed_layer"], 17)
        self.assertEqual(metrics["mean_shared_experts"], [8.] * 40)
        mismatch = report.call_args_list[1].kwargs
        self.assertEqual((mismatch["reference_id"], mismatch["candidate_id"]), (1234, 3000))
        self.assertEqual((mismatch["reference_gap"], mismatch["candidate_gap"]), (5., 5.))
        self.assertIsNone(mismatch["first_route_change"])
        repeated = tuple(np.repeat(x, 3, axis=0) for x in ref)
        mixed = tuple(x.copy() for x in repeated)
        mixed[2][:2] = altered[2]
        report.reset_mock()
        compare_layers("split", repeated, mixed,
                       [("split", [1, 2], 1), ("split", [1, 2], 2), ("other", [2], 1)])
        metrics = report.call_args_list[0].kwargs
        self.assertEqual((metrics["histories"], metrics["histories_with_changes"]), (2, 1))
        self.assertGreater(metrics["mean_tv"], 0)
        self.assertAlmostEqual(metrics["history_mean_tv"], metrics["mean_tv"] * .75, places=5)
        altered[1][0, 3, 0] = 255
        ref[2][0, 3000] = 5
        report.reset_mock()
        self.assertEqual(compare_layers("tie", ref, altered, [("synthetic", [0], 1)]), 1)
        mismatch = report.call_args_list[1].kwargs
        self.assertEqual(mismatch["first_route_change"], 3)
        self.assertEqual(mismatch["reference_gap"], 0.)
        altered[1][0, 3, 0] = altered[1][0, 3, 1]
        with self.assertRaises(RuntimeError):
            validate_samples(altered, 1)

    def test_client_labels(self):
        def tool(**args):
            return dict(index=0, type="function", id="one",
                        function=dict(name="fetch_url", arguments=json.dumps(args)))
        labels = dict(running="Reading", completed="Read")
        url = "https://example.org/"
        valid = tool(url=url, __labels__=labels)
        self.assertEqual(check_client_call(valid, "fetch_url"), url)
        for bad in [tool(url=url, labels__=labels), tool(url=url, __labels__=list(labels)),
                    tool(url=url, __labels__={"completed": "Read"}), tool(__labels__=labels),
                    tool(url=url, __labels__=labels, extra=3)]:
            with self.assertRaises(RuntimeError):
                check_client_call(bad, "fetch_url")

        def event(**kwargs):
            return b"data: " + json.dumps(kwargs).encode()
        start = event(choices=[dict(delta=dict(tool_calls=[valid]))])
        finish = event(choices=[dict(delta={}, finish_reason="tool_calls")])
        usage = event(choices=[], usage={"completion_tokens": 80})
        done = b"data: [DONE]"
        lines = [start, finish, usage, done]
        self.assertEqual(read_tool_stream(lines)[0]["function"], valid["function"])
        for invalid in (lines[:-1], [start, start, finish, usage, done], [start, usage, done],
                        [start, event(error={}), done], [start, finish, done]):
            with self.assertRaises(RuntimeError):
                read_tool_stream(invalid)

    def test_million_stream(self):
        def event(t, n, text, cached=0):
            meta = dict(prompt_tokens=1_000_000, cached_tokens=cached, completion_tokens=n)
            return t, b"data: " + json.dumps(dict(meta_info=meta, text=text)).encode()

        lines = [event(12, 2, " or"), event(13, 8, "ange"), event(14, 12, "."),
                 event(15, 12, ""), (16, b"data: [DONE]")]
        result = summarize_million(lines, 2, 1_000_000, 12)
        self.assertTrue(result["matched"])
        self.assertEqual(result["prefill_tps"], 100_000)
        self.assertEqual(result["decode_tps"], 5)
        self.assertEqual(result["wall_s"], 12)
        self.assertEqual(result["events"], 3)
        for invalid in (lines[:2], [event(12, 2, "orange", 1), *lines[1:]],
                        [lines[0], event(13, 1, ""), *lines[2:]]):
            with self.assertRaises(RuntimeError):
                summarize_million(invalid, 2, 1_000_000, 12)

    @patch("quality.report")
    @patch("quality.subprocess.check_output")
    def test_answer_order(self, encode, report):
        encode.side_effect = lambda cmd, input: str(input[0]).encode()
        options = dict(label=list("1234"), text=list("wxyz"))
        records = [dict(row_idx=i, row=dict(id=i, choices=options, question="?", answerKey="3"))
                   for i in range(100)]
        class Input:
            def read_bytes(self):
                return json.dumps(dict(rows=records)).encode()
        args = type("Options", (), dict(arc=Input(), tokenizer="stub", config="stub"))
        prompts, answers, letters = questions(args)
        self.assertEqual(len(prompts), 100)
        self.assertTrue(np.all(answers == letters[2]))
        self.assertEqual(letters[2], ord("C"))
        records[0]["truncated_cells"] = ["question"]
        with self.assertRaises(RuntimeError):
            questions(args)

    @patch("workloads.report")
    def test_historical(self, report):
        salts = set()
        class Server:
            def call(self, route, body, timeout):
                salts.add(body["cache_salt"])
                params = body["sampling_params"]
                return {"meta_info": dict(cached_tokens=0, completion_tokens=params["max_new_tokens"],
                                          prompt_tokens=len(body.get("input_ids", [])), kv_storage="bf16",
                                          time_to_first_token=2., completion_tokens_per_second=200.)}
        historical(Server())
        self.assertEqual(len(salts), 52)
        rows = [call.kwargs for call in report.call_args_list]
        self.assertEqual([x["tps"] for x in rows if x["stage"] == "historical_prefill"], [8192.] * 2)
        self.assertAlmostEqual(rows[-1]["sampled"], 200.)
        self.assertAlmostEqual(rows[-2]["greedy"], 200.)

    @patch("numerical.subprocess.check_output", return_value=b"1 2 3 4 5")
    def test_no_repeated_suffix(self, encode):
        args = type("Options", (), dict(tokenizer="stub", config="stub", count=2))
        self.assertEqual(fixture(args, "docs", 2), ([1, 2], [3, 4]))
        with self.assertRaises(RuntimeError):
            fixture(args, "docs", 4)

    def test_numerics(self):
        ref = np.zeros((2, VOCAB), np.float32)
        other = ref.copy()
        good = compare(ref, other, [0, 1])
        self.assertEqual(good["changed_fp32"], 0)
        self.assertEqual(good["top_changes"], 0)
        self.assertEqual(good["reference_hits"], 1)
        self.assertEqual(good["mean_tv"], 0)
        other[0, 1] = 15
        other[1, 2] = -0.0
        changed = compare(ref, other, [0, 1])
        self.assertEqual(changed["top_changes"], 1)
        self.assertEqual(changed["changed_fp32"], 2)
        self.assertGreater(changed["mean_kl"], 0)
        self.assertGreater(changed["candidate_nll"], changed["reference_nll"])
        summary = aggregate([good, changed])
        self.assertEqual(summary["rows"], 4)
        self.assertEqual(summary["top_changes"], 1)
        self.assertAlmostEqual(summary["mean_tv"], changed["mean_tv"] / 2)
        other[1, 2] = np.nan
        with self.assertRaises(RuntimeError):
            compare(ref, other, [0, 1])
        with self.assertRaises(RuntimeError):
            compare(ref, other[:1], [0, 1])

    def test_reference_alignment(self):
        labels = [1, 2]
        req = sglang_request([3, 4], labels)
        self.assertEqual(req["input_ids"], [3, 4, 1, 2])
        self.assertEqual(req["logprob_start_len"], 1)
        meta = dict(prompt_tokens=4, cached_tokens=0,
                    input_token_logprobs=[[None, 4], [-.1, 1], [-.3, 2]],
                    input_top_logprobs=[None, [[-.1, 1]], [[-.3, 2]]])
        scores = np.array([[0., 1., 0.], [0., 0., 1.]])
        record = {"meta_info": meta}
        paired = compare_sglang(record, labels, scores, scores[::-1], 2)
        self.assertAlmostEqual(paired["sglang_nll"], .2)
        self.assertEqual(paired["sglang_reference_top_changes"], 0)
        self.assertEqual(paired["sglang_candidate_top_changes"], 2)
        with self.assertRaises(RuntimeError):
            compare_sglang(record, labels[::-1], scores, scores, 2)
        meta["cached_tokens"] = 1
        with self.assertRaises(RuntimeError):
            compare_sglang(record, labels, scores, scores, 2)

    def test_fixture_boundaries(self):
        def encode(text):
            return [0] if text == " sky" else list(text.encode())
        for length in (256, 262112, 262113, 262144, 1048544):
            offsets = []
            for percent in (0, 50, 100):
                ids, pos = retrieval_fixture(encode, length, percent)
                self.assertEqual(len(ids), length)
                self.assertTrue(bytes(ids[pos:pos+64]).startswith(b"The secret color for the willow"))
                self.assertNotIn(b"orange", bytes(ids[-42:]))
                offsets.append(pos)
            self.assertTrue(offsets[0] < offsets[1] < offsets[2])
        for size, percent in ((255, 0), (1048545, 0), (300, 101)):
            with self.assertRaises(RuntimeError):
                retrieval_fixture(encode, size, percent)

    def test_common_decode_window(self):
        a = dict(start=1., events=[(2., 1), (3., 4), (4., 6), (5., 9)])
        b = dict(start=1.5, events=[(3., 2), (4.5, 5), (6., 9)])
        # From t=3 to t=5, streams add 5 and 3 tokens. Full traffic spans 1..6.
        self.assertEqual(overlap([a, b]), (8, 2., 5.))
        with self.assertRaises(RuntimeError):
            overlap([a, dict(start=4., events=[(5., 1), (6., 3)])])

    @patch("concurrency.report")
    @patch("concurrency.stream")
    def test_decode_widths(self, stream, report):
        class Server:
            def call(self, route, body=None):
                if route == "/server_info":
                    return dict(active_requests=0, max_batch=8)
                options = body["sampling_params"]
                if options["speculative_rejection"]:
                    raise AssertionError("Expected isolated RNG controls")
                return dict(meta_info=dict(cached_tokens=0), output_ids=[options["seed"]] * 96)

        stream.return_value = dict(start=0., first=1., end=4., count=256,
                                   events=[(1., 1), (3., 256)], gaps=[2000.])
        decode_widths(Server())
        self.assertEqual(stream.call_count, 3 * (1 + 6 + 7 + 8))
        self.assertEqual(report.call_args_list[0].kwargs["matched"], 21)
        results = [call.kwargs for call in report.call_args_list[1:]]
        self.assertEqual([r["clients"] for r in results], [1, 6, 7, 8])
        for r in results:
            self.assertEqual(r["common_tps"], r["clients"] * 255 / 2)
            self.assertEqual(r["total_tps"], r["clients"] * 256 / 4)

    def test_burst_timing(self):
        first = dict(start=2., first=2.125, end=4., count=20, gaps=[2., 5.])
        queued = dict(start=2., first=4., end=6., count=20, gaps=[1., 3.])
        result = summarize([[first, queued]])
        self.assertEqual(result["total_tps"], 10)
        self.assertEqual(result["client_tps"], 7.5)
        self.assertEqual(result["p95_first_ms"], 2000)
        self.assertEqual(result["p95_gap_ms"], 5)
        self.assertEqual(result["tokens"], 40)
        self.assertEqual(percentile([2, 1], .5), 1)
        with self.assertRaises(RuntimeError):
            percentile([], .95)

    def test_color_order(self):
        colors("Red, then BLUE.", ["red", "blue"])
        with self.assertRaises(RuntimeError):
            colors("Blue, red.", ["red", "blue"])

    @patch("sys.argv", ["release.py", "context_http", "--context-repeats", "3"])
    @patch("release.report")
    @patch("release.Monitor")
    @patch("release.Trial")
    @patch("workloads.context_http")
    def test_context_repeats(self, run, trial, monitor, report):
        main()
        self.assertEqual(run.call_count, 3)
        trial.return_value.running.assert_called_once_with()
        self.assertTrue(all(c.args == (trial.return_value,) for c in run.call_args_list))

    @patch("sys.argv", ["release.py", "throughput", "clients"])
    @patch("release.report")
    @patch("release.Monitor")
    @patch("release.Trial")
    @patch("release.throughput", return_value=False)
    @patch("workloads.clients")
    def test_speed_miss_still_checks_server(self, clients, rate, trial, monitor, report):
        with self.assertRaises(SystemExit) as result:
            main()
        self.assertEqual(result.exception.code, 2)
        clients.assert_called_once_with(trial.return_value)
        trial.return_value.running.return_value.__exit__.assert_called_once_with(None, None, None)
        monitor.return_value.__exit__.assert_called_once_with(None, None, None)

    @patch("release.report")
    @patch("release.subprocess.Popen")
    def test_thresholds(self, start, report):
        proc = start.return_value.__enter__.return_value
        proc.wait.return_value = 0
        server = type("Trial", (), dict(key="fixture", port=1234))
        proc.stdout = ['{"writing":200,"code":300}']
        self.assertTrue(throughput(server))
        for row in ['{"writing":199.9,"code":350}', '{"writing":220,"code":299}']:
            proc.stdout = [row]
            self.assertFalse(throughput(server))
        proc.stdout = []
        with self.assertRaises(RuntimeError):
            throughput(server)


if __name__ == "__main__":
    unittest.main()
