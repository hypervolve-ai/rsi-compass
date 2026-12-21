"""Read-only inspection and HTML plotting CLI for an iterative evolution store.

Usage::

    uv run python -m evolution.search --store jobs/evolution/<job> status
    uv run python -m evolution.search --store jobs/evolution/<job> nodes [--status evaluated]
    uv run python -m evolution.search --store jobs/evolution/<job> plot --out evolution.html
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from evolution.search.algorithm import best
from evolution.search.plot import write_plot
from evolution.search.store import Store


def _emit(value: object) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def _cmd_status(store: Store, _args: argparse.Namespace) -> int:
    nodes = store.fetch_nodes()
    meta = store.fetch_meta()
    leader = best(nodes)
    counts: dict[str, int] = {}
    for node in nodes:
        counts[node.status] = counts.get(node.status, 0) + 1
    _emit(
        {
            "store": str(store.root),
            "meta": meta,
            "counts": counts,
            "total_nodes": len(nodes),
            "best_node": leader.id if leader else None,
            "best_reward": leader.reward if leader else None,
        }
    )
    return 0


def _cmd_nodes(store: Store, args: argparse.Namespace) -> int:
    for node in store.fetch_nodes(*args.status):
        print(json.dumps(asdict(node), sort_keys=True, default=str))
    return 0


def _cmd_plot(store: Store, args: argparse.Namespace) -> int:
    out = args.out if args.out is not None else (store.root / "evolution.html")
    written = write_plot(store, out)
    _emit({"plot": str(written)})
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evolution.search", description=__doc__)
    parser.add_argument("--store", type=Path, required=True, help="Evolution store directory")
    sub = parser.add_subparsers(dest="command", required=True)

    status = sub.add_parser("status", help="Print evolution metadata, node counts, and best score")
    status.set_defaults(action=_cmd_status)

    nodes = sub.add_parser("nodes", help="Print each node as JSON lines, oldest first")
    nodes.add_argument("--status", action="append", default=[], help="Filter by node status")
    nodes.set_defaults(action=_cmd_nodes)

    plot = sub.add_parser("plot", help="Render self-contained HTML plot from the store")
    plot.add_argument("--out", type=Path, default=None, help="Output HTML file path")
    plot.set_defaults(action=_cmd_plot)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    store_path = args.store / "store.db"
    if not store_path.is_file():
        raise SystemExit(f"No store.db found in {args.store}")
    with Store(args.store, readonly=True) as store:
        return args.action(store, args)


if __name__ == "__main__":
    raise SystemExit(main())
