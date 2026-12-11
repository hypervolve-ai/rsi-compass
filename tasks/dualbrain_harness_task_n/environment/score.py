"""Run the unchanged task scorer with the addresses actually used by the browser."""

import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from urllib.parse import urlsplit, urlunsplit


def canonical_url(value):
    parsed = urlsplit(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("A site address must be an HTTP(S) URL without credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("A site base address cannot contain a query or fragment")
    host = parsed.hostname
    if ":" in host:
        host = "[" + host + "]"
    port = parsed.port
    if port is not None and (parsed.scheme, port) not in (("http", 80), ("https", 443)):
        host += ":" + str(port)
    return urlunsplit((parsed.scheme, host, parsed.path.rstrip("/"), "", ""))


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--upstream", type=Path, default=Path("/opt/task-evaluator"))
    args, rest = parser.parse_known_args(argv)
    if os.environ.get("WA_SITES_MODE", "docker") != "docker":
        raise ValueError("Only Docker websites are supported")
    sys.path.insert(0, str(args.upstream))
    import sites

    docker_addresses = sites.instance_env

    def canonical_docker_addresses(instance, host="localhost"):
        addresses = docker_addresses(instance, host)
        return {key: canonical_url(value) for key, value in addresses.items()}

    def apply(instance, host="localhost"):
        addresses = canonical_docker_addresses(instance, host)
        os.environ.update(addresses)
        for name in sites.ALL_WA_VARS:
            os.environ.setdefault("WA_" + name, "todo")
        if "--answer-file" in rest:
            directory = Path(rest[rest.index("--answer-file") + 1]).parent
            receipt = directory / "scorer-addresses.json"
            receipt.write_text(
                json.dumps(
                    {"instance": instance, "source": "docker_instance", "addresses": addresses},
                    indent=2,
                )
                + "\n"
            )
        return addresses

    sites.instance_env = canonical_docker_addresses
    sites.apply_instance_env = apply
    if (args.upstream / "sites_gateway.py").is_file():
        import sites_gateway

        # Upstream score.py queries sites_gateway.instance_env alongside sites.instance_env
        # to support gateway pods. Disable gateway state reads in Docker-only runs.
        def _reject_gateway(*_args, **_kwargs):
            raise ValueError("Only Docker websites are supported")

        sites_gateway.instance_env = lambda instance, host="localhost": {}
        sites_gateway.apply_instance_env = _reject_gateway
    sys.argv = [str(args.upstream / "score.py"), *rest]
    runpy.run_path(str(args.upstream / "score.py"), run_name="__main__")


if __name__ == "__main__":
    main()
