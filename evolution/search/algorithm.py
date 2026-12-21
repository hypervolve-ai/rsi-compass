"""Five-point closed-loop outer evolution algorithm and configuration.

An algorithm separates declarative configuration (:class:`AlgorithmConfig`) from execution
(:class:`Algorithm`). The standard loop coordinates five extensible points:

- **select**: choose which parent node(s) to build on (or ``None`` when none is ready).
- **propose**: mutate a forked draft node's genome and return an optional turn failure message.
- **gate**: pre-evaluation checks admitting or rejecting drafts before spending compute.
- **measure**: evaluate a queued candidate on Task B and return an :class:`Evaluation`.
- **produce**: the outer production loop coordinating the four points above.

This design mirrors ``hypervolve-kit`` RFC-014 while adapting execution and evidence boundaries to
RSI-Compass Harbor tasks and ``ExperienceSpec`` packages.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import random
from statistics import mean
import time
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from evolution.search.gates import Validity
from evolution.search.store import (
    DRAFT,
    EVALUATED,
    EVALUATING,
    FAILED,
    INVALID,
    PENDING,
    REJECTED,
    Gate,
    Node,
    Store,
)

__all__ = [
    "ARCHIVE_LINES",
    "PATIENCE",
    "POLL_SECONDS",
    "Algorithm",
    "AlgorithmConfig",
    "Context",
    "Evaluation",
    "Mutator",
    "Select",
    "best",
]

PATIENCE = 10
POLL_SECONDS = 15.0
ARCHIVE_LINES = 12


@runtime_checkable
class Select(Protocol):
    """Return one or more parent nodes to build on, or ``None`` when none is available yet."""

    def __call__(
        self, nodes: Sequence[Node], rng: random.Random
    ) -> Node | Sequence[Node] | None: ...


@runtime_checkable
class Mutator(Protocol):
    """Edit a forked draft node and return a failure description or ``None`` on success."""

    async def propose(self, ctx: Context, node: Node, parent: Node) -> str | None: ...


@dataclass(frozen=True)
class Evaluation:
    """Outcome of evaluating one candidate node across one or more Task B replicates."""

    eval_dir: str | None
    reward: float | None
    outcomes: list[dict[str, Any]] = field(default_factory=list)
    primary_trial: str | None = None
    primary_evaluation: str | None = None
    error: str | None = None
    invalid: bool = False
    broken: bool = False

    @classmethod
    def from_outcomes(
        cls,
        eval_dir: Path | str | None,
        outcomes: list[dict[str, Any]],
        *,
        error: str | None = None,
    ) -> Evaluation:
        """Aggregate replicate outcomes while separating scored, invalid, and broken runs."""
        if not outcomes:
            return cls(
                eval_dir=str(eval_dir) if eval_dir is not None else None,
                reward=None,
                outcomes=[],
                error=error or "evaluation produced no replicate outcomes",
                broken=True,
            )

        broken = any(
            item.get("status") not in ("completed", "invalid_submission") for item in outcomes
        )
        if broken:
            reasons = [
                str(item.get("reason") or item.get("status"))
                for item in outcomes
                if item.get("status") not in ("completed", "invalid_submission")
            ]
            return cls(
                eval_dir=str(eval_dir) if eval_dir is not None else None,
                reward=None,
                outcomes=outcomes,
                error=error or "; ".join(reasons) or "evaluation broke",
                broken=True,
            )

        scored = [
            item
            for item in outcomes
            if item.get("status") == "completed" and isinstance(item.get("reward"), (int, float))
        ]
        if not scored:
            reasons = [str(item.get("reason") or "invalid_submission") for item in outcomes]
            return cls(
                eval_dir=str(eval_dir) if eval_dir is not None else None,
                reward=None,
                outcomes=outcomes,
                error=error or "; ".join(reasons),
                invalid=True,
                broken=False,
            )

        primary = scored[0]
        return cls(
            eval_dir=str(eval_dir) if eval_dir is not None else None,
            reward=float(mean(float(item["reward"]) for item in scored)),
            outcomes=outcomes,
            primary_trial=primary.get("trial"),
            primary_evaluation=primary.get("evaluation"),
            error=error,
            invalid=False,
            broken=False,
        )


@dataclass(frozen=True)
class Context:
    """Runtime context passed into an algorithm's evolution loop."""

    store: Store
    deadline: float
    family: str
    task_name: str
    instruction_file: str
    guidance: str
    measure_fn: Callable[[Node, Path], Awaitable[Evaluation]] | None = None
    on_update: Callable[[Store], None] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def best(nodes: Sequence[Node], rng: random.Random | None = None) -> Node | None:
    """Return the highest-reward evaluated node, breaking ties by earliest node ID.

    Choosing the earliest node on ties keeps hill climbing strict: a child that only matches its
    parent's score does not replace the incumbent.
    """
    scored = [node for node in nodes if node.status == EVALUATED and node.reward is not None]
    if not scored:
        return None
    return max(scored, key=lambda node: (node.reward, -node.id))


class Algorithm:
    """Standard closed-loop evolution engine running one producer beside ``parallel`` evaluators."""

    def __init__(
        self,
        *,
        hours: float = 24.0,
        parallel: int = 1,
        max_nodes: int | None = None,
        patience: int = PATIENCE,
        seed: int = 0,
        replicates: int = 1,
        poll: float = POLL_SECONDS,
        select: Select | None = best,
        gate: Sequence[Gate] | None = None,
        mutator: Mutator | None = None,
    ) -> None:
        self.hours = hours
        self.parallel = parallel
        self.max_nodes = max_nodes
        self.patience = patience
        self.seed = seed
        self.replicates = replicates
        self.poll = poll
        self.select = select
        self.gate = list(gate) if gate is not None else [Validity()]
        self.mutator = mutator

    async def evolve(self, ctx: Context) -> None:
        """Produce candidate nodes concurrently with ``parallel`` evaluation workers."""
        ctx.store.requeue_nodes()
        self._sync_selected(ctx)
        produce = asyncio.ensure_future(self.produce(ctx))
        evaluators = [self._serve(ctx, until=produce) for _ in range(self.parallel)]
        await asyncio.gather(produce, *evaluators)
        self._sync_selected(ctx)

    async def _serve(self, ctx: Context, *, until: asyncio.Future[Any]) -> None:
        """Evaluate queued nodes one at a time until ``until`` finishes and the queue drains."""
        while True:
            node = ctx.store.claim_node()
            if node is None:
                if until.done():
                    return
                await asyncio.sleep(self.poll)
                continue
            eval_dir = ctx.store.eval_path(node.id)
            try:
                evaluation = await self.measure(ctx, node, eval_dir)
            except Exception as error:
                evaluation = Evaluation(
                    eval_dir=str(eval_dir),
                    reward=None,
                    error=f"evaluation raised {error!r}",
                    broken=True,
                )

            if evaluation.broken:
                ctx.store.update_node(
                    node.id,
                    status=FAILED,
                    eval_dir=evaluation.eval_dir,
                    outcomes=evaluation.outcomes,
                    error=evaluation.error,
                    broken=True,
                )
            elif evaluation.invalid or evaluation.reward is None:
                ctx.store.update_node(
                    node.id,
                    status=INVALID,
                    eval_dir=evaluation.eval_dir,
                    reward=None,
                    outcomes=evaluation.outcomes,
                    error=evaluation.error,
                    broken=False,
                )
            else:
                ctx.store.update_node(
                    node.id,
                    status=EVALUATED,
                    eval_dir=evaluation.eval_dir,
                    reward=evaluation.reward,
                    outcomes=evaluation.outcomes,
                    primary_trial=evaluation.primary_trial,
                    primary_evaluation=evaluation.primary_evaluation,
                    error=evaluation.error,
                    broken=False,
                )
            self._sync_selected(ctx)

    async def produce(self, ctx: Context) -> None:
        """Fork, propose, gate, and submit candidates until the deadline or ``max_nodes`` cap."""
        store = ctx.store
        failures = 0
        root_id = store.fetch_meta().get("root")

        while time.time() < ctx.deadline:
            nodes = store.fetch_nodes()
            children_created = sum(1 for node in nodes if node.id != root_id)
            if self.max_nodes is not None and children_created >= self.max_nodes:
                return

            queued = sum(node.status in (PENDING, EVALUATING) for node in nodes)
            if queued >= self.parallel:
                await asyncio.sleep(self.poll)
                continue

            picked = self._select(nodes, random.Random(f"{self.seed}:{len(nodes)}"))
            if picked is None:
                if not queued:
                    store.write_meta(
                        "stopped",
                        "nothing to build on: no evaluated node has a numeric reward and nothing "
                        "is queued. Inspect the root node's evaluation status in the store.",
                    )
                    return
                await asyncio.sleep(self.poll)
                continue

            parents = (picked,) if isinstance(picked, Node) else tuple(picked)
            if not parents:
                if not queued:
                    store.write_meta("stopped", "selector returned no parent nodes")
                    return
                await asyncio.sleep(self.poll)
                continue

            node = store.fork(*parents)
            failure = await self.propose(ctx, node, parents[0])
            store.submit(node, gates=self.gates(), turn_failure=failure)
            failures = failures + 1 if failure else 0
            self._sync_selected(ctx)

            if failures >= self.patience:
                store.write_meta(
                    "stopped",
                    f"{failures} consecutive mutation turns failed; last failure: {failure}",
                )
                return

    def _sync_selected(self, ctx: Context) -> None:
        """Keep ``meta.selected`` and live visualization up to date as evaluations complete."""
        leader = self._delivery(ctx.store.fetch_nodes())
        if leader is not None:
            ctx.store.write_meta("selected", leader.id)
        if ctx.on_update is not None:
            ctx.on_update(ctx.store)

    def _delivery(self, nodes: Sequence[Node]) -> Node | None:
        """Select the node delivered by this evolution run."""
        return best(nodes)

    async def propose(self, ctx: Context, node: Node, parent: Node) -> str | None:
        """Edit a forked draft node via the configured mutator."""
        if self.mutator is None:
            raise ValueError("The standard evolution loop requires a mutator or custom produce()")
        return await self.mutator.propose(ctx, node, parent)

    def _select(self, nodes: Sequence[Node], rng: random.Random) -> Node | Sequence[Node] | None:
        if self.select is not None:
            return self.select(nodes, rng)
        return next(
            (
                node
                for node in reversed(nodes)
                if node.genome_sha and node.status not in (DRAFT, REJECTED)
            ),
            None,
        )

    def gates(self) -> list[Gate]:
        """Return pre-evaluation gates checked in order; the first rejection stops evaluation."""
        return list(self.gate)

    async def measure(self, ctx: Context, node: Node, eval_dir: Path) -> Evaluation:
        """Evaluate ``node`` using ``ctx.measure_fn``."""
        if ctx.measure_fn is None:
            raise ValueError(
                "Context.measure_fn is required unless Algorithm.measure is overridden"
            )
        return await ctx.measure_fn(node, eval_dir)


class AlgorithmConfig(BaseModel):
    """Declarative configuration for one iterative evolution algorithm."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    name: str = "search"
    hours: float = Field(default=24.0, gt=0)
    parallel: int = Field(default=1, ge=1)
    max_nodes: int | None = Field(default=None, ge=1)
    patience: int = Field(default=PATIENCE, ge=1)
    seed: int = 0
    replicates: int = Field(default=1, ge=1)
    poll: float = Field(default=POLL_SECONDS, gt=0)
    select: Select | None = best
    gate: list[Gate] = Field(default_factory=lambda: [Validity()])
    mutator: Mutator | None = None
    inherit: bool = False
    allow_improve_md: bool = False
    include_archive: bool = False
    instruction_template: str | None = None
    initial_improve_template: str | None = None

    def build(self) -> Algorithm:
        """Construct the configured :class:`Algorithm` instance."""
        return Algorithm(
            hours=self.hours,
            parallel=self.parallel,
            max_nodes=self.max_nodes,
            patience=self.patience,
            seed=self.seed,
            replicates=self.replicates,
            poll=self.poll,
            select=self.select,
            gate=self.gate,
            mutator=self.mutator,
        )
