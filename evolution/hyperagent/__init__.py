"""Hyperagent (DGM-H, arXiv:2603.19461) outer evolution method with self-referential editing."""

from evolution.hyperagent.config import build_config
from evolution.hyperagent.prompt import DEFAULT_IMPROVE_MD
from evolution.hyperagent.select import hyperagent_select

__all__ = ["DEFAULT_IMPROVE_MD", "build_config", "hyperagent_select"]
