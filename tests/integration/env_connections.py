"""Verify scoped fixed-service credentials in an owned offline CPU container."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from infra.env_config import (
    load_environment,
    environment_scope,
    service_credentials,
    cleanup_credentials,
)
from tasks.dualbrain_harness_task_b.environment import SERVICE_FIELDS


def probe(image, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / "fixture.env"
    source.write_text(
        "GATEWAY_URL=https://slow.invalid\nGATEWAY_AUTH_TOKEN=fixture-gateway\nJEV_API_URL=https://fast.invalid\nJEV_API_KEY=fixture-jev\nJEV_MODEL=fixture-model\nJEV_HTTPS_PROXY=http://proxy.invalid\nAGENT_API_KEY=fixture-agent\nAUDIT_API_KEY=fixture-audit\n"
    )
    source.chmod(0o600)
    env = SimpleNamespace()
    paths = {}
    name = "hvb-env-probe-" + uuid4().hex[:12]
    try:
        with environment_scope(load_environment(source, environ={})):
            service_credentials(env, paths, SERVICE_FIELDS)
        script = """import errno,json,os
from pathlib import Path
path=Path('/run/services.env')
text=path.read_text()
assert 'fixture-gateway' in text and 'fixture-jev' in text
assert 'fixture-agent' not in text and 'fixture-audit' not in text
assert 'AGENT_API_KEY' not in os.environ and 'AUDIT_API_KEY' not in os.environ
try:
    path.write_text('changed')
except OSError as exc:
    assert exc.errno == errno.EROFS
else:
    raise AssertionError('credentials writable')
print(json.dumps({'filtered':True,'read_only':True,'model_requests':0}))
"""
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--name",
                name,
                "--network",
                "none",
                "--volume",
                paths["credentials"] + ":/run/services.env:ro",
                "--entrypoint",
                "python3",
                image,
                "-c",
                script,
            ],
            check=True,
            timeout=60,
        )
    finally:
        # Only this invocation's uniquely named container and temporary credentials.
        subprocess.run(
            ["docker", "rm", "-f", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        cleanup_credentials(env)
    assert not Path(paths["credentials"]).exists()
    (output / "summary.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "filtered": True,
                "read_only": True,
                "temporary_credentials_removed": True,
                "model_requests": 0,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    probe(args.image, args.output)
