"""Check readiness on an idle GPU pair without installing a service."""
import argparse
import os
import secrets
import subprocess
import time
import tomllib
from pathlib import Path

from release import ROOT, Trial, check, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="local.toml")
    parser.add_argument("--slots", type=int, choices=(2, 8))
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument("--warm", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    config = tomllib.loads(Path(args.config).read_text())
    server = config.get("server", {})
    trial = Trial(args)
    unit = "cordite-readiness-" + secrets.token_hex(12) + ".service"
    props = ["Type=notify", "NotifyAccess=main", "TimeoutStartSec=15min", "RuntimeMaxSec=5min",
             "TimeoutStopSec=90s", "MemoryHigh=28G", "MemoryMax=29G", "MemorySwapMax=0",
             "LimitCORE=0", "UMask=0077", "NoNewPrivileges=yes",
             "UnsetEnvironment=BRAVE_SEARCH_KEY_FILE BRAVE_SEARCH_API_KEY"]
    command = ["systemd-run", "--user", "--quiet", "--collect", "--unit=" + unit,
               "--working-directory=" + str(ROOT), "--setenv=CORDITE_API_KEY",
               "--setenv=CUDA_VISIBLE_DEVICES=0,1", *("--property=" + p for p in props),
               "/usr/bin/bash", "scripts/idle.sh", "build/sm86/cordite", "serve",
               "--config", args.config, "--bind", "127.0.0.1", "--port", str(trial.port)]
    if args.slots:
        command.extend(["--slots", str(args.slots)])
    if args.cache_mib is not None:
        command.extend(["--cache-mib", str(args.cache_mib)])
    if args.warm:
        command.append("--warm")
    start = time.monotonic()
    subprocess.run(command, env=dict(os.environ, CORDITE_API_KEY=trial.key), check=True)
    try:
        ready = time.monotonic() - start
        check(trial.call("/health")["status"] == "ok", "Health after READY=1")
        models = {item["id"] for item in trial.call("/v1/models")["data"]}
        info = trial.call("/server_info")
        slots = args.slots or server.get("slots", 8)
        context = 1048576 if server.get("long_kv") else 262144
        check(trial.model in models and info["served_model_name"] == trial.model
              and info["max_running_requests"] == slots and info["context_length"] == context
              and info["supports_vision"] == server.get("vision", False), "Unexpected configuration")
        for explicit in (False, True):
            params = dict(model="test/alias" if server.get("accept_any_model_name", True) else trial.model,
                          messages=[dict(role="user", content="Capital of France? Only one word.")],
                          temperature=0)
            if explicit:
                params.update(reasoning_effort="off", max_tokens=16)
            answer = trial.call("/v1/chat/completions", params)["choices"][0]["message"]
            check("paris" in (answer.get("content") or "").lower(), "Missing answer")
            if explicit:
                check(not answer.get("reasoning_content"), "Direct answer override")
        check(trial.metrics()["cordite_errors_total"] == 0, "Scheduler failure")
        report(stage="service", ready_seconds=round(ready, 2), slots=slots, context=context,
               vision=info["supports_vision"], tensor_rows=info["tensor_prefill_rows"],
               host_mib=args.cache_mib or config["cache_mib"], warm=args.warm, passed=True)
    finally:
        subprocess.run(["systemctl", "--user", "stop", unit], check=True)


if __name__ == "__main__":
    main()
