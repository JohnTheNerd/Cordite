"""Run synthetic native release checks inside scripts/guarded.sh."""
import argparse
import contextlib
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def report(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def guarded_group():
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(":")[-1].lstrip("/")
    for field, expected in (("memory.max", 29 << 30), ("memory.high", 28 << 30), ("memory.swap.max", 0)):
        check((group / field).read_text().strip() == str(expected), "Run via scripts/guarded.sh")
    lock = Path(os.environ["XDG_RUNTIME_DIR"]) / "cordite-validation.lock"
    fd = Path("/proc/self/fd/9")
    check(fd.exists() and fd.samefile(lock), "Missing idle-window guard lock")
    return group


class Monitor:
    """Read-only monitoring for the whole trial, including warmup and teardown."""
    def __init__(self):
        self.group = guarded_group()
        self.done = threading.Event()
        self.peak = [0, 0]
        self.free = [1 << 20, 1 << 20]
        self.anon = 0
        self.samples = 0
        self.error = None
        self.initial = self.events()
        self.thread = threading.Thread(target=self.watch)

    def events(self):
        return {k: int(v) for k, v in (r.split() for r in (self.group / "memory.events").read_text().splitlines())}

    def sample(self):
        data = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,memory.free",
                                        "--format=csv,nounits,noheader"], timeout=10, text=True)
        rows = data.splitlines()
        check(len(rows) >= 2, "Two GPUs required")
        for i, row in enumerate(rows[:2]):
            temp, free = map(int, row.split(","))
            self.peak[i] = max(self.peak[i], temp)
            self.free[i] = min(self.free[i], free)
        stats = dict(line.split() for line in (self.group / "memory.stat").read_text().splitlines())
        self.anon = max(self.anon, int(stats["anon"]) >> 20)
        self.samples += 1

    def watch(self):
        try:
            while not self.done.wait(5):
                self.sample()
                if self.samples % 12 == 0:
                    report(stage="monitor", samples=self.samples, peak_c=self.peak,
                           minimum_free_mib=self.free, peak_anon_mib=self.anon)
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()
        events = {k: n - self.initial[k] for k, n in self.events().items()}
        report(stage="resources", samples=self.samples, peak_c=self.peak, minimum_free_mib=self.free,
               peak_anon_mib=self.anon, memory_events=events)
        if self.error:
            raise self.error
        check(not any(events[k] for k in ("max", "oom", "oom_kill")), "Memory guard event")


class Trial:
    def __init__(self, args):
        self.args = args
        cfg = tomllib.loads(Path(args.config).read_text())
        self.model = cfg.get("server", {}).get("name", "qwen4-35b-a3b")
        self.key = secrets.token_hex()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"

    def call(self, route, body=None, timeout=120):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            headers = {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"}
            c.request("POST" if body is not None else "GET", route,
                      json.dumps(body) if body is not None else None, headers)
            response = c.getresponse()
            data = response.read()
            check(response.status == 200, f"{route} returned {response.status}")
            return json.loads(data) if route != "/metrics" else data.decode()
        finally:
            c.close()

    def metrics(self):
        return {k: int(v) for k, v in (line.split() for line in self.call("/metrics").splitlines())}

    @contextlib.contextmanager
    def running(self):
        args = self.args
        cmd = [args.binary, "serve", "--config", args.config, "--bind", "127.0.0.1",
               "--port", str(self.port), "--slots", "8", "--vision", "--long-kv",
               "--cache-mib", str(args.cache_mib), "--hot-mib", str(args.hot_mib)]
        if getattr(args, "tensor_core", False):
            cmd.append("--tensor-core")
        if args.shard_hot:
            cmd.append("--shard-hot")
        if args.warm:
            cmd.append("--warm")
        if args.hot_mib == "device":
            cmd.append("--verify-hot")
        env = dict(os.environ, CORDITE_API_KEY=self.key)
        env.pop("BRAVE_SEARCH_API_KEY", None)
        env.pop("BRAVE_SEARCH_KEY_FILE", None)
        env.pop("NOTIFY_SOCKET", None)
        start = time.monotonic()
        self.proc = subprocess.Popen(cmd, env=env)
        self.process_path = Path("/proc") / str(self.proc.pid)
        try:
            while True:
                check(self.proc.poll() is None, "Server exited during startup")
                check(time.monotonic() - start < 420, "Server startup timed out")
                try:
                    info = self.call("/server_info", timeout=3)
                    break
                except OSError:
                    time.sleep(.2)
            automatic = args.hot_mib in ("auto", "device")
            budget = 3341 if automatic else args.hot_mib
            check(info["max_running_requests"] == 8 and info["context_length"] == 1048576
                  and info["supports_vision"] and info.get("engram_hot_auto", False) == automatic
                  and info["engram_hot_mib"] == min(budget, info["engram_capacity_mib"]),
                  "Unexpected server configuration")
            if args.shard_hot:
                check(info["engram_hot_sharded"], "NVLink sharding inactive")
            if args.hot_mib == "device":
                check(info["engram_hot_sharded"] and info["engram_device_rows"] > 0,
                      "Device lookup unavailable")
            check(self.model in {m["id"] for m in self.call("/v1/models")["data"]}, "Missing model")
            report(stage="ready", seconds=round(time.monotonic() - start, 2),
                   host_mib=args.cache_mib, hot_mib=info["engram_hot_mib"], warm=args.warm,
                   extra_mib=info.get("engram_hot_extra_mib", [0, 0]), tensor_rows=info["tensor_prefill_rows"])
            yield
            check(self.call("/server_info")["active_requests"] == 0, "Leaked active jobs")
            check(self.metrics()["cordite_errors_total"] == 0, "Scheduler failure")
        finally:
            if self.proc.poll() is None:
                self.proc.terminate()
            self.proc.wait(timeout=60)


def throughput(server):
    # Reuse the historical timed SSE workload verbatim. Never send a real key.
    command = [sys.executable, str(ROOT / "scripts/baseline.py"), "--port", str(server.port)]
    final = {}
    with subprocess.Popen(command, env=dict(os.environ, SGLANG_BENCH_KEY=server.key),
                          stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            final = json.loads(line)
            report(**final)
        check(proc.wait() == 0, "Throughput workload failed")
    check("writing" in final and "code" in final, "No median throughput results")
    passed = final["writing"] >= 200 and final["code"] >= 300
    report(stage="throughput_gate", passed=passed, writing_target=200, code_target=300)
    return passed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    timing = ("scaling", "decode_widths", "eight_stream", "interference", "chat_timing", "prefix_timing",
              "prefix_replay", "prefix_cost")
    cli.add_argument("suite", nargs="+", choices=("throughput", "clients", "stress",
                                                  "retrieval", "historical", "solo_http", "context_http",
                                                  "tool_inference",
                                                  "tool_inference_strict",
                                                  "tool_numerics", "bfcl", *timing))
    cli.add_argument("--context-repeats", type=int, default=1,
                     help="Repeat the context_http workload on the same warm server")
    cli.add_argument("--binary", default="build/sm86/cordite")
    cli.add_argument("--config", default="local.toml")
    cli.add_argument("--cache-mib", type=int, default=128)
    cli.add_argument("--hot-mib", type=lambda s: s if s in ("auto", "device") else int(s), default=1024)
    cli.add_argument("--shard-hot", action="store_true")
    cli.add_argument("--warm", action="store_true")
    cli.add_argument("--seconds", type=int, default=600)
    cli.add_argument("--length", type=int, default=1048544)
    cli.add_argument("--needle-percent", type=int, default=50)
    cli.add_argument("--bfcl-category", choices=("base", "miss_func", "miss_param", "long_context"),
                     help="Rerun one complete BFCL category for diagnosis")
    cli.add_argument("--bfcl-case", type=int, help="Only run this case ID within --bfcl-category (0..199)")
    cli.add_argument("--bfcl-pilot", action="store_true",
                     help="Time a diagnostic sample of ten episodes per category")
    cli.add_argument("--bfcl-effort", choices=("off", "low", "high", "xhigh"),
                     help="Qwen reasoning preset for BFCL (default xhigh)")
    cli.add_argument("--bfcl-max-tokens", type=int, help="Budget per model response including reasoning")
    cli.add_argument("--export-boundary", type=Path,
                     help="Save the synthetic tool_numerics prefix for the offline layer comparison")
    args = cli.parse_args()
    check(len(set(args.suite)) == len(args.suite), "Choose each workload at most once")
    check(args.context_repeats > 0 and (args.context_repeats == 1 or "context_http" in args.suite),
          "Use a positive repeat count with context_http")
    check(not args.bfcl_category or "bfcl" in args.suite, "Category selection requires bfcl")
    check(args.bfcl_case is None or (args.bfcl_category and 0 <= args.bfcl_case < 200),
          "Select a BFCL category and a case from 0 through 199")
    check(not args.bfcl_pilot or ("bfcl" in args.suite and not args.bfcl_category),
          "The BFCL pilot runs all four categories")
    check(args.bfcl_effort is None or "bfcl" in args.suite, "BFCL effort requires bfcl")
    check(args.bfcl_max_tokens is None or ("bfcl" in args.suite and 0 < args.bfcl_max_tokens <= 1048576),
          "BFCL output budget requires bfcl and a positive token count within context")
    check(not args.export_boundary or "tool_numerics" in args.suite,
          "Export requires the synthetic tool_numerics workload")
    check(256 <= args.length <= 1048544 and 0 <= args.needle_percent <= 100, "Invalid retrieval options")
    check(args.seconds > 0 and (args.hot_mib in ("auto", "device") or 0 <= args.hot_mib <= 3341)
          and 0 < args.cache_mib <= 27136,
          "Invalid duration or cache size")
    check(args.hot_mib != "device" or (args.warm and args.cache_mib >= 19532),
          "Device lookup requires full FP8 warmup")
    import workloads
    passed = True
    with Monitor():
        trial = Trial(args)
        with trial.running():
            for name in args.suite:
                report(stage="start", suite=name)
                if name in timing:
                    import concurrency
                    getattr(concurrency, name)(trial)
                elif name == "context_http":
                    for i in range(args.context_repeats):
                        report(stage="context_pass", repeat=i + 1)
                        workloads.context_http(trial)
                elif name == "throughput":
                    # Finish the health checks and remaining suites even on a speed miss.
                    passed = throughput(trial)
                    if not passed:
                        continue
                else:
                    getattr(workloads, name)(trial)
                report(stage="passed", suite=name)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
