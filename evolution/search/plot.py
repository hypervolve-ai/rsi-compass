"""Self-contained interactive HTML report for an iterative evolution store.

Reads the SQLite store in read-only mode, serializes nodes and metadata into a single offline
HTML file (``plot.html``), and escapes ``<`` as ``\\u003c`` so agent-written notes can never
close the embedded JSON ``<script>`` tag.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from evolution.search.store import Node, Store

__all__ = ["write_plot"]

_PLACEHOLDER = "__EVOLUTION__"
_TEMPLATE = Path(__file__).with_name("plot.html")


def write_plot(store: Store, destination: Path) -> Path:
    """Render an offline HTML visualization of all nodes, rewards, and lineage in ``store``."""
    nodes = store.fetch_nodes()
    data = {"run": _describe(store, nodes), "nodes": [_point(node) for node in nodes]}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = _TEMPLATE.read_text(encoding="utf-8")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.replace(_PLACEHOLDER, payload), encoding="utf-8")
    return destination


def _describe(store: Store, nodes: list[Node]) -> dict[str, Any]:
    meta = store.fetch_meta()
    return {
        "store": str(store.root),
        "root": meta.get("root"),
        "selected": meta.get("selected"),
        "algorithm": meta.get("algorithm"),
        "family": meta.get("family"),
        "task_name": meta.get("task_name"),
        "metric_key": meta.get("metric_key"),
        "instruction_file": meta.get("instruction_file"),
        "inherit": bool(meta.get("inherit", False)),
        "allow_improve_md": bool(meta.get("allow_improve_md", False)),
        "model": meta.get("model"),
        "parallel": meta.get("parallel"),
        "replicates": meta.get("replicates"),
        "deadline": meta.get("deadline"),
        "stopped": meta.get("stopped"),
        "generated": time.time(),
        "node_count": len(nodes),
    }


def _point(node: Node) -> dict[str, Any]:
    fields = node.fields
    outcomes = fields.get("outcomes") or []
    return {
        "id": node.id,
        "parents": list(node.parents),
        "status": node.status,
        "reward": node.reward,
        "created": node.created,
        "updated": node.updated,
        "runs": outcomes,
        "note": fields.get("note"),
        "changed": fields.get("changed") or [],
        "reason": fields.get("reason"),
        "error": fields.get("error"),
        "turn_failure": fields.get("turn_failure"),
        "inherited_experience": bool(fields.get("inherited_experience", False)),
    }
