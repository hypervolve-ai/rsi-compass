"""Hill Climbing algorithm recipe configuration.

Each iteration selects the highest-reward evaluated node (breaking ties by earliest node ID, so a
child that merely matches its parent does not replace the incumbent), forks its experience
package, and runs a fixed base mutator (``inherit=False``) over the ancestor lineage and parent
evidence.
"""

from __future__ import annotations

from evolution.hill_climb.prompt import HILL_CLIMB_PROMPT
from evolution.search.algorithm import PATIENCE, POLL_SECONDS, AlgorithmConfig, Mutator, best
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
    instruction_template: str = HILL_CLIMB_PROMPT,
) -> AlgorithmConfig:
    """Build an :class:`AlgorithmConfig` configured for strict Hill Climbing."""
    return AlgorithmConfig(
        name="hill_climb",
        hours=hours,
        parallel=parallel,
        max_nodes=max_nodes,
        patience=patience,
        seed=seed,
        replicates=replicates,
        poll=poll,
        select=best,
        gate=[Validity(require_improve_md=False, require_experience=True)],
        mutator=mutator,
        inherit=False,
        allow_improve_md=False,
        include_archive=False,
        instruction_template=instruction_template,
    )
