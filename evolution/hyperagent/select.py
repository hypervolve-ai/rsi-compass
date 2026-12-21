"""DGM-H (arXiv:2603.19461, Appendix A.2) weighted parent selection for Hyperagent."""

from __future__ import annotations

from collections.abc import Sequence
import math
import random

from evolution.search.store import EVALUATED, INVALID, Node

__all__ = ["hyperagent_select"]


def _sigmoid(x: float) -> float:
    """Compute ``1 / (1 + exp(-x))`` without overflowing for large negative ``x``."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def hyperagent_select(nodes: Sequence[Node], rng: random.Random) -> Node | None:
    """Sample a parent from scored nodes biased toward top performers and less-explored parents.

    Uses the DGM-H weight:

        w_i = sigmoid(10 * (reward_i - mean(top_3_rewards))) / (1 + evaluated_children_i)

    Only ``evaluated`` nodes with a finite numeric reward are eligible parents. A child increments
    its parent's denominator once its Task B evaluation finishes (``evaluated`` or ``invalid``);
    ``rejected``, ``failed``, ``pending``, ``evaluating``, and ``draft`` children are excluded.
    The top node always has ``reward >= mean(top_3)``, so its sigmoid is at least 0.5 and weights
    never all vanish.
    """
    scored = [node for node in nodes if node.status == EVALUATED and node.reward is not None]
    if not scored:
        return None

    child_counts = {node.id: 0 for node in nodes}
    for node in nodes:
        if node.status not in (EVALUATED, INVALID):
            continue
        for parent_id in node.parents:
            if parent_id in child_counts:
                child_counts[parent_id] += 1

    top_three = sorted((float(node.reward) for node in scored), reverse=True)[:3]
    midpoint = sum(top_three) / len(top_three)
    weights = [
        _sigmoid(10.0 * (float(node.reward) - midpoint)) / (1.0 + child_counts[node.id])
        for node in scored
    ]
    return rng.choices(scored, weights=weights, k=1)[0]
