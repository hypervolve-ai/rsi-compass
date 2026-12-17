"""Hyperagent (DGM-H) algorithm recipe configuration.

Combines DGM-H weighted parent selection (:func:`evolution.hyperagent.select.hyperagent_select`)
with self-referential inheritance (``inherit=True``, ``allow_improve_md=True``,
``include_archive=True``):

- Each mutation turn loads the selected parent's frozen ``ExperienceSpec`` into the mutator
  container so improving task capability also improves child generation.
- Each mutation turn renders the parent's own editable ``genome/improve.md`` template.
- Each mutation turn sees the bounded read-only full ``/archive`` alongside the parent's detailed
  ``/evidence`` snapshot.
"""

from __future__ import annotations

from evolution.hyperagent.prompt import DEFAULT_IMPROVE_MD
from evolution.hyperagent.select import hyperagent_select
from evolution.search.algorithm import PATIENCE, POLL_SECONDS, AlgorithmConfig, Mutator
from evolution.search.gates import Validity

__all__ = ["build_config"]


def build_config(
    *,
    hours: float = 24.0,
    max_nodes: int | None = None,
    parallel: int = 1,
    replicates: int = 1,
    patience: int = PATIENCE,
    poll: float = POLL_SECONDS,
    seed: int = 0,
    mutator: Mutator | None = None,
    initial_improve_template: str = DEFAULT_IMPROVE_MD,
) -> AlgorithmConfig:
    """Build an :class:`AlgorithmConfig` configured for DGM-H Hyperagent search."""
    return AlgorithmConfig(
        name="hyperagent",
        hours=hours,
        parallel=parallel,
        max_nodes=max_nodes,
        patience=patience,
        seed=seed,
        replicates=replicates,
        poll=poll,
        select=hyperagent_select,
        gate=[Validity(require_improve_md=True, require_experience=False)],
        mutator=mutator,
        inherit=True,
        allow_improve_md=True,
        include_archive=True,
        initial_improve_template=initial_improve_template,
    )
