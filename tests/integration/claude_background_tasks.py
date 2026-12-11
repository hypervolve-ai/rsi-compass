"""Reproduce a headless turn ending before its background command, without a model or GPU."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evolution.skills_evolve.runtime import build_evolution_task, evolution_job_config
from evolution.skills_evolve.model_relay import model_gateway, prepare_offline_cli
from campaigns.posttrain.campaign import trial_in
from infra.agent_runtime import CLI_ARTIFACTS, DEFAULT_CACHE, write_identity


def probe(output, image, lock, mode, agent_config=None):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence = output / "evidence"
    evidence.mkdir()
    (evidence / "trace.txt").write_text("Synthetic background task regression")
    task = output / "task"
    seconds = 8 if mode == "timeout" else 60
    build_evolution_task(
        task,
        image,
        seconds,
        guidance="Read /evidence/trace.txt and verify background task collection.",
    )
    calls = []
    process_commands = [
        (
            "set -e\n"
            'printf \'import time; time.sleep(300)\\n\' > /app/work/hvb_probe_worker.py; nohup python3 /app/work/hvb_probe_worker.py >/app/work/worker.log 2>&1 & pid=$!; echo $pid > /app/work/worker.pid; sleep 0.3; python3 -c \'from pathlib import Path; p=Path("/proc")/Path("/app/work/worker.pid").read_text().strip(); Path("/app/work/worker.start").write_text((p/"stat").read_text().rsplit(")",1)[1].split()[19])\'; cp /app/work/hvb_probe_worker.py /app/work/hvb_other_worker.py; nohup python3 /app/work/hvb_other_worker.py >/app/work/other.log 2>&1 & echo $! > /app/work/other.pid; sleep 0.2'
        ),
        (
            "set -e\n"
            "pkill -A -f hvb_probe_worker.py && printf PKILL_RETURNED > /app/output/pkill-ran.txt"
        ),
        (
            "set -e\n"
            "python3 - <<'PY'\n"
            "from pathlib import Path\n"
            "pid=Path('/app/work/worker.pid').read_text().strip(); p=Path('/proc')/pid\n"
            "assert not p.exists() or (p/'stat').read_text().rsplit(')',1)[1].split()[0]=='Z', 'Selected worker was not stopped'\n"
            "other=Path('/proc')/Path('/app/work/other.pid').read_text().strip()\n"
            "assert (other/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z', 'Unrelated worker was stopped'\n"
            "Path('/app/output/target-stopped.txt').write_text('TARGET_STOPPED_OTHER_ALIVE')\n"
            "PY\n"
            'nohup python3 /app/work/hvb_probe_worker.py >/app/work/worker.log 2>&1 & pid=$!; echo $pid > /app/work/worker.pid; sleep 0.3; python3 -c \'from pathlib import Path; p=Path("/proc")/Path("/app/work/worker.pid").read_text().strip(); Path("/app/work/worker.start").write_text((p/"stat").read_text().rsplit(")",1)[1].split()[19])\''
        ),
        (
            "set -e\n"
            "python3 - <<'PY'\n"
            "import os,signal,time\n"
            "from pathlib import Path\n"
            "pid=int(Path('/app/work/worker.pid').read_text()); proc=Path('/proc')/str(pid)\n"
            "fields=(proc/'stat').read_text().rsplit(')',1)[1].split()\n"
            "assert fields[0]!='Z' and fields[19]==Path('/app/work/worker.start').read_text(), 'Worker or its identity was lost'\n"
            "assert b'hvb_probe_worker.py' in (proc/'cmdline').read_bytes()\n"
            "fd=os.pidfd_open(pid)\n"
            "try: signal.pidfd_send_signal(fd,signal.SIGTERM)\n"
            "finally: os.close(fd)\n"
            "for _ in range(100):\n"
            " if not proc.exists() or (proc/'stat').read_text().rsplit(')',1)[1].split()[0]=='Z': break\n"
            " time.sleep(0.02)\n"
            "else: raise RuntimeError('Owned worker did not stop')\n"
            "other=Path('/proc')/Path('/app/work/other.pid').read_text().strip()\n"
            "assert (other/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'\n"
            "Path('/app/output/final.txt').write_text('COLLECTED')\n"
            "PY"
        ),
    ]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.startswith("/v1/messages/count_tokens"):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"input_tokens": 1}')
                return
            calls.append(body)
            ordinal = len(calls)
            if mode == "process-control" and ordinal <= len(process_commands):
                content = {
                    "type": "tool_use",
                    "id": f"call_process_{ordinal}",
                    "name": "Bash",
                    "input": {
                        "command": process_commands[ordinal - 1],
                        "description": "Synthetic process ownership regression",
                    },
                }
            elif mode == "process-control":
                content = {"type": "text", "text": "Completed."}
            elif ordinal == 1:
                content = {
                    "type": "tool_use",
                    "id": "call_background",
                    "name": "Bash",
                    "input": {
                        "command": "sleep 20; printf BACKGROUND_DONE > /app/output/background.txt",
                        "run_in_background": True,
                        "description": "Background command that must survive an end_turn",
                    },
                }
            elif ordinal == 3:
                content = {
                    "type": "tool_use",
                    "id": "call_collect",
                    "name": "Bash",
                    "input": {
                        "command": 'test "$(cat /app/output/background.txt)" = BACKGROUND_DONE && printf COLLECTED > /app/output/final.txt',
                        "description": "Collect the result after the background completion notification",
                    },
                }
            else:
                content = {
                    "type": "text",
                    "text": "Waiting for notification." if ordinal == 2 else "Completed.",
                }
            stop = "tool_use" if content["type"] == "tool_use" else "end_turn"
            message = {
                "id": f"msg_{ordinal}",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            }
            start = {**content, "input": {}} if stop == "tool_use" else {"type": "text", "text": ""}
            delta = (
                {"type": "input_json_delta", "partial_json": json.dumps(content["input"])}
                if stop == "tool_use"
                else {"type": "text_delta", "text": content["text"]}
            )
            events = [
                {"type": "message_start", "message": message},
                {"type": "content_block_start", "index": 0, "content_block": start},
                {"type": "content_block_delta", "index": 0, "delta": delta},
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop, "stop_sequence": None},
                    "usage": {"output_tokens": 1},
                },
                {"type": "message_stop"},
            ]
            wire = "".join(
                "event: " + event["type"] + "\ndata: " + json.dumps(event) + "\n\n"
                for event in events
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(wire)))
            self.end_headers()
            self.wfile.write(wire)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            agent = {
                "import_path": "infra.claude_agent:PreparedClaude",
                "model_name": "claude-opus-5",
                "model_api_key_name": "ANTHROPIC_API_KEY",
                "env": {
                    "ANTHROPIC_API_KEY": "${HVB_FIXTURE_KEY}",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                    "CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "0",
                    "BASH_DEFAULT_TIMEOUT_MS": "86400000",
                    "BASH_MAX_TIMEOUT_MS": "86400000",
                },
                "base_url": f"http://127.0.0.1:{server.server_port}",
                "kwargs": {
                    "version": lock["version"],
                    "runtime": {
                        **{key: lock[key] for key in ("sha256", "archive_sha256", "tree_sha256")},
                        "cache_dir": str(DEFAULT_CACHE),
                    },
                },
            }
            if agent_config is not None:
                preset = json.loads(agent_config.read_text())
                agent["model_name"] = preset["model_name"]
                agent["env"] = {**preset.get("env", {}), **agent["env"]}
                agent["kwargs"] = {**preset.get("kwargs", {}), **agent["kwargs"]}
            prepare_offline_cli(agent, os.environ)
            with model_gateway(agent, {}) as (selected, mount):
                config = evolution_job_config(
                    task,
                    evidence,
                    selected,
                    "background-probe",
                    output,
                    seconds,
                    gateway_mount=mount,
                )
                write_identity(output / "job.json", config)
                with (output / "harbor.log").open("w") as log:
                    subprocess.run(
                        ["harbor", "run", "-c", str(output / "job.json")],
                        cwd=ROOT,
                        env={
                            **os.environ,
                            "PYTHONPATH": str(ROOT),
                            "HVB_FIXTURE_KEY": "local-fixture-key",
                        },
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=300,
                    )
        finally:
            server.shutdown()
            thread.join()
    trial, result = trial_in(output / "jobs/evolution/background-probe")
    completed = trial / "artifacts/app/output/final.txt"
    exception = result.get("exception_info")
    report = {
        "version": lock["version"],
        "mode": mode,
        "request_count": len(calls),
        "output_collected": completed.is_file(),
        "exception_type": exception.get("exception_type") if exception else None,
        "model_api_called": False,
        "gpu": False,
        "trial": str(trial),
    }
    write_identity(output / "observed.json", report)
    write_identity(output / "requests.json", calls)
    assert json.loads((trial / "environment/research/collection.json").read_text())["completed"]
    if mode == "timeout":
        assert report["exception_type"] == "AgentTimeoutError", report
        assert not completed.exists(), report
        assert not (trial / "artifacts/app/output/background.txt").exists(), report
    else:
        assert not exception, report
        assert completed.exists() and completed.read_text() == "COLLECTED", report
        assert len(calls) >= 4, report
        if mode == "process-control":
            assert (trial / "artifacts/app/output/pkill-ran.txt").read_text() == "PKILL_RETURNED", (
                report
            )
            assert (
                trial / "artifacts/app/output/target-stopped.txt"
            ).read_text() == "TARGET_STOPPED_OTHER_ALIVE", report
            results = {
                item["tool_use_id"]: item
                for message in calls[-1]["messages"]
                for item in message.get("content", [])
                if isinstance(item, dict) and item.get("type") == "tool_result"
            }
            for tool_id in ("call_process_1", "call_process_2", "call_process_3", "call_process_4"):
                assert not results[tool_id].get("is_error"), results[tool_id]
    write_identity(output / "result.json", {"status": "passed", **report})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--runtime-lock", type=Path)
    parser.add_argument(
        "--mode", choices=("complete", "timeout", "process-control"), default="complete"
    )
    parser.add_argument("--agent-config", type=Path)
    args = parser.parse_args()
    lock = (
        json.loads(args.runtime_lock.read_text())
        if args.runtime_lock
        else CLI_ARTIFACTS["claude-code"]
    )
    probe(args.output, args.image, lock, args.mode, args.agent_config)
