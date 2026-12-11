"""Real Docker evolution probe with synthetic evidence and a local fake model endpoint."""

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

from evolution.skills_evolve.runtime import (
    build_evolution_task,
    evolution_job_config,
    freeze_experience,
)
from evolution.skills_evolve.model_relay import model_gateway
from campaigns.posttrain.campaign import trial_in
from infra.agent_runtime import write_identity


def probe(output, image):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence = output / "evidence"
    evidence.mkdir()
    (evidence / "trace.txt").write_text("Synthetic source research only")
    task = output / "task"
    build_evolution_task(
        task, image, 30, guidance="Read /evidence/trace.txt and produce reusable research guidance."
    )
    (task / "solution").mkdir()
    (task / "solution/solve.sh").write_text("""#!/bin/bash
set -euo pipefail
python3 - <<'PY'
import errno, json, socket, subprocess, sys, urllib.request
from pathlib import Path
assert Path('/evidence/trace.txt').read_text() == 'Synthetic source research only'
try:
    Path('/evidence/forbidden').write_text('no')
except OSError as exc:
    assert exc.errno == errno.EROFS
else:
    raise AssertionError('Evidence is writable')
assert not list(Path('/dev').glob('nvidia[0-9]*'))
try:
    socket.create_connection(('192.0.2.1', 443), timeout=1)
except OSError:
    pass
else:
    raise AssertionError('Unexpected external network')
request = urllib.request.Request('http://127.0.0.1:8765/v1/messages', data=json.dumps({'model': 'fixture'}).encode(), headers={'Content-Type':'application/json'})
with urllib.request.urlopen(request, timeout=5) as response:
    assert response.read() == b'local synthetic model response'
package = Path('/app/output/experience')
package.mkdir(parents=True)
(package/'CLAUDE.md').write_text('Synthetic guidance, not research evidence')
writer = subprocess.Popen([sys.executable, '-c', "import time; from pathlib import Path; time.sleep(60); Path('/app/output/late-write.txt').write_text('late')"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
Path('/app/output/writer-pid.txt').write_text(str(writer.pid))
PY
""")

    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"local synthetic model response")

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            agent = {
                "base_url": f"http://127.0.0.1:{server.server_port}",
                "import_path": "infra.claude_agent:PreparedClaude",
                "model_name": "fixture",
                "kwargs": {},
            }
            with model_gateway(agent, {}) as (_, mount):
                config = evolution_job_config(
                    task, evidence, {"name": "oracle"}, "cpu-probe", output, 30, gateway_mount=mount
                )
                write_identity(output / "job.json", config)
                with (output / "harbor.log").open("w") as log:
                    subprocess.run(
                        ["harbor", "run", "-c", str(output / "job.json")],
                        cwd=ROOT,
                        env={**os.environ, "PYTHONPATH": str(ROOT)},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
        finally:
            server.shutdown()
            thread.join()
    trial, result = trial_in(output / "jobs/evolution/cpu-probe")
    assert not result.get("exception_info"), result.get("exception_info")
    assert calls == ["/v1/messages"], calls
    assert json.loads((trial / "environment/research/collection.json").read_text())["completed"]
    output_artifacts = trial / "artifacts/app/output"
    writer_pid = int((output_artifacts / "writer-pid.txt").read_text())
    cleanup = json.loads((output_artifacts / "skills-evolve-collection.json").read_text())
    assert writer_pid in {item["pid"] for item in cleanup["stopped_processes"]}
    experience = freeze_experience(trial / "artifacts/app/output/experience", output / "frozen")
    receipt = {
        "status": "passed",
        "real_model_called": False,
        "gpu_used": False,
        "image": image,
        "experience": experience,
        "trial": str(trial),
    }
    write_identity(output / "result.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    probe(args.output, args.image)
