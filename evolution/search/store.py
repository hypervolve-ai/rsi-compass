"""SQLite-backed evolution store: node lineage, queue states, and genome life cycle.

Every candidate is a node in ``<root>/store.db`` alongside its frozen genome directory under
``<root>/nodes/<id>/genome``. Its ``status`` is the queue it sits in::

    draft ──submit──► pending ──claim──► evaluating ──► evaluated | invalid | failed
      └─────submit──► rejected

- ``evaluated``: evaluation completed cleanly and produced a numeric reward.
- ``invalid``: evaluation completed cleanly, but the candidate failed to deliver a valid
  submission (distinct from a legitimate ``0.0`` score and from an infrastructure failure).
- ``failed``: evaluation broke due to infrastructure or scoring errors after exhausting retries.
- ``rejected``: pre-evaluation scope, diff, or validity gate refused the draft before spending
  evaluation compute.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Protocol, runtime_checkable

from evolution.search.genome import (
    diff_genomes,
    fork_genome,
    freeze_genome_readonly,
    freeze_node_experience,
    genome_digest,
    init_root_genome,
    outside_genome_scope,
    prune_genome_bytecode,
)

__all__ = [
    "DRAFT",
    "EVALUATED",
    "EVALUATING",
    "FAILED",
    "INVALID",
    "PENDING",
    "REJECTED",
    "Gate",
    "Node",
    "Store",
]

DRAFT = "draft"
PENDING = "pending"
EVALUATING = "evaluating"
EVALUATED = "evaluated"
INVALID = "invalid"
FAILED = "failed"
REJECTED = "rejected"


@runtime_checkable
class Gate(Protocol):
    """Returns a rejection reason string, or ``None`` to admit the candidate."""

    def __call__(self, store: Store, node: Node, parent: Node) -> str | None: ...


_COLUMNS = ("status", "genome_dir", "genome_sha", "experience_sha", "eval_dir", "reward")
_BUSY_MS = 600_000
_DDL = (
    """CREATE TABLE IF NOT EXISTS node (
        id INTEGER PRIMARY KEY,
        status TEXT NOT NULL,
        genome_dir TEXT,
        genome_sha TEXT,
        experience_sha TEXT,
        eval_dir TEXT,
        reward REAL,
        fields TEXT NOT NULL,
        created REAL NOT NULL,
        updated REAL NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS edge (
        parent INTEGER NOT NULL REFERENCES node(id),
        child INTEGER NOT NULL REFERENCES node(id),
        PRIMARY KEY (parent, child)
    )""",
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
)


@dataclass(frozen=True)
class Node:
    """One candidate version in an evolution search and its recorded outcome."""

    id: int
    parents: tuple[int, ...]
    status: str
    genome_dir: str | None
    genome_sha: str | None
    experience_sha: str | None
    eval_dir: str | None
    reward: float | None
    fields: dict[str, Any]
    created: float
    updated: float


class Store:
    """Persistent SQLite evolution store living at ``<root>/store.db``."""

    def __init__(self, root: Path, *, readonly: bool = False) -> None:
        self.root = Path(root)
        self.path = self.root / "store.db"
        self.readonly = readonly
        self._connection: sqlite3.Connection | None = None
        # Store is shared between the asyncio loop and worker threads (e.g. asyncio.to_thread
        # mutation/evaluation helpers), so serialize SQLite access on a single reentrant lock.
        self._lock = threading.RLock()

    def node_dir(self, node_id: int) -> Path:
        """Return the per-node directory holding genome, turn logs, note, and eval metadata."""
        return self.root / "nodes" / str(node_id)

    def genome_path(self, node_id: int) -> Path:
        """Return the path to a node's genome directory."""
        return self.node_dir(node_id) / "genome"

    def frozen_experience_path(self, node_id: int) -> Path:
        """Return the path to a node's verified read-only ExperienceSpec directory."""
        return self.node_dir(node_id) / "frozen-experience"

    def turn_dir(self, node_id: int) -> Path:
        """Return the directory holding a node's mutation turn artifacts."""
        return self.node_dir(node_id) / "turn"

    def eval_path(self, node_id: int) -> Path:
        """Return the directory holding a node's host-side evaluation metadata and logs."""
        return self.node_dir(node_id) / "eval"

    def start(
        self,
        *,
        instruction_file: str,
        allow_improve_md: bool = False,
        initial_experience: Path | None = None,
        improve_template: str | None = None,
    ) -> Node:
        """Create the root node idempotently, or return the existing root on resume."""
        root_id = self.fetch_meta().get("root")
        if root_id is not None:
            return self.fetch_node(int(root_id))

        root = self.add_node(status=DRAFT)
        genome = init_root_genome(
            self.genome_path(root.id),
            initial_experience=initial_experience,
            improve_template=improve_template,
        )
        experience = freeze_node_experience(genome, self.frozen_experience_path(root.id))
        sha = freeze_genome_readonly(genome)
        self.write_meta("root", root.id)
        self.write_meta("instruction_file", instruction_file)
        self.write_meta("allow_improve_md", allow_improve_md)
        updates: dict[str, Any] = {
            "genome_dir": str(genome),
            "genome_sha": sha,
            "experience_sha": experience["tree_sha256"] if experience else None,
            "status": PENDING,
        }
        if experience is not None:
            updates["experience"] = experience
        return self.update_node(root.id, **updates)

    def fork(self, *parents: Node) -> Node:
        """Create a draft node copying the primary parent's genome with edges to all parents."""
        if not parents:
            raise ValueError("A node must be forked from at least one parent")
        for parent in parents:
            if (
                parent.genome_dir is None
                or parent.genome_sha is None
                or parent.status in (DRAFT, REJECTED)
            ):
                raise ValueError(
                    f"Node {parent.id} is {parent.status} and cannot be forked as a parent"
                )
        node = self.add_node(parents=tuple(parent.id for parent in parents), status=DRAFT)
        genome = fork_genome(Path(parents[0].genome_dir), self.genome_path(node.id))
        return self.update_node(
            node.id,
            genome_dir=str(genome),
            genome_sha=parents[0].genome_sha,
        )

    def submit(
        self,
        node: Node,
        *,
        gates: Sequence[Gate] = (),
        turn_failure: str | None = None,
    ) -> Node:
        """Validate, diff, run gates, freeze the draft genome, and queue or reject the node."""
        if node.status != DRAFT:
            raise ValueError(f"Node {node.id} is {node.status}; only a draft may be submitted")
        if not node.parents:
            raise ValueError(f"Draft node {node.id} has no parent")
        meta = self.fetch_meta()
        parent = self.fetch_node(node.parents[0])
        allow_improve_md = bool(meta.get("allow_improve_md", False))
        genome = Path(node.genome_dir) if node.genome_dir else self.genome_path(node.id)

        note_path = self.node_dir(node.id) / "note.md"
        note = note_path.read_text(encoding="utf-8").strip() if note_path.is_file() else None

        changed: list[str] = []
        outside: list[str] = []
        reason: str | None = None
        sha: str | None = None

        try:
            prune_genome_bytecode(genome)
            outside = outside_genome_scope(genome, allow_improve_md=allow_improve_md)
            changed = diff_genomes(Path(parent.genome_dir), genome)
            sha = genome_digest(genome)
        except (OSError, ValueError) as error:
            reason = str(error)

        if reason is None:
            if outside:
                reason = f"it changes {len(outside)} path(s) outside allowed genome scope"
            elif not changed:
                reason = "it changes nothing"

        self.update_node(
            node.id,
            genome_sha=sha,
            changed=changed,
            outside=outside,
            note=note,
            turn_failure=turn_failure,
        )

        submitted = self.fetch_node(node.id)
        for gate in () if reason else gates:
            reason = gate(self, submitted, parent)
            if reason:
                break

        experience: dict[str, str] | None = None
        if reason is None:
            try:
                experience = freeze_node_experience(genome, self.frozen_experience_path(node.id))
                sha = freeze_genome_readonly(genome)
            except (OSError, ValueError, UnicodeDecodeError) as error:
                reason = f"failed to freeze experience package: {error}"

        status = PENDING if reason is None else REJECTED
        updates: dict[str, Any] = {
            "status": status,
            "reason": reason,
            "genome_sha": sha,
            "experience_sha": experience["tree_sha256"] if experience else None,
        }
        if experience is not None:
            updates["experience"] = experience
        return self.update_node(node.id, **updates)

    def add_node(
        self, *, parents: tuple[int, ...] = (), status: str = DRAFT, **fields: object
    ) -> Node:
        """Insert a new node row and its parent edges."""
        columns, extra = _split(fields)
        now = time.time()
        with self._transaction() as connection:
            cursor = connection.execute(
                "INSERT INTO node (status, genome_dir, genome_sha, experience_sha, eval_dir, "
                "reward, fields, created, updated) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    status,
                    columns.get("genome_dir"),
                    columns.get("genome_sha"),
                    columns.get("experience_sha"),
                    columns.get("eval_dir"),
                    columns.get("reward"),
                    json.dumps(extra, sort_keys=True),
                    now,
                    now,
                ),
            )
            node_id = int(cursor.lastrowid)
            connection.executemany(
                "INSERT INTO edge (parent, child) VALUES (?, ?)",
                [(parent_id, node_id) for parent_id in parents],
            )
        return self.fetch_node(node_id)

    def fetch_node(self, node_id: int) -> Node:
        """Return a single node by ID."""
        rows = self._select("WHERE id = ?", (node_id,))
        if not rows:
            raise KeyError(f"No node {node_id} in {self.path}")
        return rows[0]

    def fetch_nodes(self, *statuses: str) -> list[Node]:
        """Return nodes matching ``statuses`` (or all nodes when omitted), oldest first."""
        if not statuses:
            return self._select("", ())
        marks = ", ".join("?" for _ in statuses)
        return self._select(f"WHERE status IN ({marks})", statuses)

    def update_node(self, node_id: int, **values: object) -> Node:
        """Update columns and merge JSON ``fields`` for ``node_id``."""
        columns, extra = _split(values)
        with self._transaction() as connection:
            row = connection.execute("SELECT fields FROM node WHERE id = ?", (node_id,)).fetchone()
            if row is None:
                raise KeyError(f"No node {node_id} in {self.path}")
            merged = {**json.loads(row["fields"]), **extra}
            assignments = ", ".join(f"{name} = ?" for name in columns)
            connection.execute(
                f"UPDATE node SET {assignments}{', ' if columns else ''}fields = ?, updated = ? "
                "WHERE id = ?",
                (*columns.values(), json.dumps(merged, sort_keys=True), time.time(), node_id),
            )
        return self.fetch_node(node_id)

    def claim_node(self) -> Node | None:
        """Atomically move the oldest ``pending`` node to ``evaluating``."""
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT id FROM node WHERE status = ? ORDER BY id LIMIT 1", (PENDING,)
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE node SET status = ?, updated = ? WHERE id = ?",
                (EVALUATING, time.time(), row["id"]),
            )
        return self.fetch_node(int(row["id"]))

    def requeue_nodes(self) -> list[int]:
        """Return interrupted ``evaluating`` nodes to ``pending`` and reject abandoned drafts."""
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT id FROM node WHERE status = ? ORDER BY id", (EVALUATING,)
            ).fetchall()
            connection.execute(
                "UPDATE node SET status = ?, updated = ? WHERE status = ?",
                (PENDING, time.time(), EVALUATING),
            )
            draft_rows = connection.execute(
                "SELECT id, fields FROM node WHERE status = ? ORDER BY id", (DRAFT,)
            ).fetchall()
            now = time.time()
            for draft in draft_rows:
                merged = {
                    **json.loads(draft["fields"]),
                    "reason": "abandoned draft from interrupted run",
                }
                connection.execute(
                    "UPDATE node SET status = ?, fields = ?, updated = ? WHERE id = ?",
                    (REJECTED, json.dumps(merged, sort_keys=True), now, draft["id"]),
                )
        return [int(row["id"]) for row in rows]

    def fetch_meta(self) -> dict[str, Any]:
        """Return all evolution-level metadata key-value pairs."""
        with self._lock:
            rows = self._connect().execute("SELECT key, value FROM meta").fetchall()
        return {row["key"]: json.loads(row["value"]) for row in rows}

    def write_meta(self, key: str, value: object) -> None:
        """Persist one JSON-serializable metadata value."""
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value)),
            )

    def close(self) -> None:
        """Close the underlying SQLite connection if open."""
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exception: object) -> None:
        self.close()

    def _select(self, where: str, values: tuple[Any, ...]) -> list[Node]:
        with self._lock:
            connection = self._connect()
            rows = connection.execute(f"SELECT * FROM node {where} ORDER BY id", values).fetchall()
            edges = connection.execute("SELECT parent, child FROM edge ORDER BY parent").fetchall()
        parents: dict[int, list[int]] = {}
        for edge in edges:
            parents.setdefault(int(edge["child"]), []).append(int(edge["parent"]))
        nodes: list[Node] = []
        for row in rows:
            node_id = int(row["id"])
            nodes.append(
                Node(
                    id=node_id,
                    parents=tuple(parents.get(node_id, ())),
                    status=str(row["status"]),
                    genome_dir=row["genome_dir"],
                    genome_sha=row["genome_sha"],
                    experience_sha=row["experience_sha"],
                    eval_dir=row["eval_dir"],
                    reward=row["reward"],
                    fields=json.loads(row["fields"]),
                    created=float(row["created"]),
                    updated=float(row["updated"]),
                )
            )
        return nodes

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        if self.readonly:
            raise ValueError("Cannot write to a read-only Store")
        with self._lock:
            connection = self._connect()
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")

    def _connect(self) -> sqlite3.Connection:
        with self._lock:
            if self._connection is None and self.readonly:
                self._connection = self._open_readonly()
            if self._connection is None:
                self.root.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(
                    self.path,
                    timeout=_BUSY_MS / 1000,
                    isolation_level=None,
                    check_same_thread=False,
                )
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute(f"PRAGMA busy_timeout={_BUSY_MS}")
                connection.execute("PRAGMA foreign_keys=ON")
                for statement in _DDL:
                    connection.execute(statement)
                self._connection = connection
            return self._connection

    def _open_readonly(self) -> sqlite3.Connection:
        # On read-only mounts without a -wal sidecar, SQLite refuses ordinary WAL opens;
        # immutable=1 reads the finalized database safely without creating -wal/-shm files.
        wal = self.path.with_name(f"{self.path.name}-wal")
        query = "mode=ro" if wal.exists() else "mode=ro&immutable=1"
        connection = sqlite3.connect(
            f"{self.path.resolve().as_uri()}?{query}",
            uri=True,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        return connection


def _split(values: dict[str, object]) -> tuple[dict[str, object], dict[str, object]]:
    columns = {name: value for name, value in values.items() if name in _COLUMNS}
    extra = {name: value for name, value in values.items() if name not in _COLUMNS}
    return columns, extra
