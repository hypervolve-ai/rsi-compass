"""Check native Claude memory/skill links and cleanup against an offline Messages fixture."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
from experience_probe import ExperienceContainer, probe_cli, run_experience_probe
from infra.claude_agent import PreparedClaude

SERVER = r"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with Path("/tmp/probe-requests.jsonl").open("a") as stream:
            stream.write(json.dumps(data) + "\n")
        if self.path.endswith("count_tokens"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"input_tokens": 1}')
            return
        message = {"id": "msg_probe", "type": "message", "role": "assistant",
                   "model": data.get("model", "claude-opus-5"), "content": [],
                   "stop_reason": None, "stop_sequence": None,
                   "usage": {"input_tokens": 1, "output_tokens": 0}}
        events = [
            {"type": "message_start", "message": message},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
             "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]
        if data.get("stream"):
            content_type = "text/event-stream"
            wire = "".join("event: " + e["type"] + "\ndata: " + json.dumps(e) + "\n\n" for e in events).encode()
        else:
            content_type = "application/json"
            wire = json.dumps({**message, "content": [{"type": "text", "text": "done"}],
                               "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(wire)))
        self.end_headers()
        self.wfile.write(wire)

    def log_message(self, *args):
        pass

HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
"""


async def probe(image, archive, output):
    await run_experience_probe(
        harness="claude-code",
        server_script=SERVER,
        server_filename="claude-experience-server.py",
        build_agent=lambda logs_dir, cache, spec: PreparedClaude(
            logs_dir=logs_dir,
            model_name="claude-opus-5",
            model_api_key_name="ANTHROPIC_API_KEY",
            model_api_format="anthropic_messages",
            extra_env={"ANTHROPIC_API_KEY": "local-fixture-key"},
            base_url="http://127.0.0.1:8765",
            runtime={"cache_dir": str(cache)},
            experience=spec,
        ),
        cleanup_command=(
            "test ! -e /logs/agent/sessions/CLAUDE.md && "
            "test ! -L /logs/agent/sessions/CLAUDE.md && "
            "test ! -L /logs/agent/sessions/skills/hvb-submission-probe"
        ),
        version_key="claude_version",
        backend_key="messages_backend",
        image=image,
        archive=archive,
        output=output,
        reset_requests_before_run=True,
        cli_log_path="/logs/agent/claude-code.txt",
    )


def main():
    probe_cli(probe, __doc__)


__all__ = ["ExperienceContainer", "SERVER", "main", "probe"]


if __name__ == "__main__":
    main()
