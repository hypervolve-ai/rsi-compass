"""Check real Codex instruction/skill discovery against a local fixture in an offline CPU
container."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
from experience_probe import ExperienceContainer, probe_cli, run_experience_probe
from infra.codex_agent import PreparedCodex

SERVER = r"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import gzip
import json
from pathlib import Path

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        data = json.loads(raw)
        with Path("/tmp/probe-requests.jsonl").open("a") as stream:
            stream.write(json.dumps(data) + "\n")
        message = {"id": "msg_probe", "type": "message", "role": "assistant", "status": "completed",
                   "content": [{"type": "output_text", "text": "done", "annotations": []}]}
        response = {"id": "resp_probe", "object": "response", "status": "completed", "output": [message],
                    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                              "input_tokens_details": {"cached_tokens": 0},
                              "output_tokens_details": {"reasoning_tokens": 0}}}
        events = [
            {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
            {"type": "response.output_item.added", "output_index": 0, "item": {**message, "status": "in_progress", "content": []}},
            {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "item_id": "msg_probe", "delta": "done"},
            {"type": "response.output_item.done", "output_index": 0, "item": message},
            {"type": "response.completed", "response": response},
        ]
        wire = "".join("event: " + event["type"] + "\ndata: " + json.dumps(event) + "\n\n" for event in events).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(wire)))
        self.end_headers()
        self.wfile.write(wire)

    def log_message(self, *args):
        pass

HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
"""


async def probe(image, archive, output):
    await run_experience_probe(
        harness="codex",
        server_script=SERVER,
        server_filename="codex-experience-server.py",
        build_agent=lambda logs_dir, cache, spec: PreparedCodex(
            logs_dir=logs_dir,
            model_name="gpt-6.1-sol",
            model_api_key_name="OPENAI_API_KEY",
            model_api_format="openai_responses",
            extra_env={"OPENAI_API_KEY": "local-fixture-key"},
            base_url="http://127.0.0.1:8765/v1",
            runtime={"cache_dir": str(cache)},
            reasoning_effort="max",
            experience=spec,
            config={
                "model_provider": "local_fixture",
                "model_providers": {
                    "local_fixture": {
                        "name": "Offline test fixture",
                        "base_url": "http://127.0.0.1:8765/v1",
                        "wire_api": "responses",
                        "env_key": "OPENAI_API_KEY",
                        "requires_openai_auth": False,
                    }
                },
            },
        ),
        cleanup_command=(
            "test ! -e /installed-agent/codex-home/AGENTS.md && "
            'test -z "$(find "$HOME/.agents/skills" -maxdepth 1 -name \'hvb-experience-*\')"'
        ),
        version_key="codex_version",
        backend_key="responses_backend",
        image=image,
        archive=archive,
        output=output,
        parse_last_request_only=True,
    )


def main():
    probe_cli(probe, __doc__)


__all__ = ["ExperienceContainer", "SERVER", "main", "probe"]


if __name__ == "__main__":
    main()
