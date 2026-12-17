"""Hill Climbing outer evolution method: strict incumbent selection with a fixed mutator."""

from evolution.hill_climb.config import build_config
from evolution.hill_climb.prompt import HILL_CLIMB_PROMPT

__all__ = ["HILL_CLIMB_PROMPT", "build_config"]
