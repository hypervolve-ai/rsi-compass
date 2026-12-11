#!/usr/bin/env python3
"""Run terminus2opt_task_n with a caller-selected Harbor research agent."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from infra.task_launcher import run_harbor
from tasks.terminus2opt_task_n.spec import SPEC
from tasks.terminus2opt_common.launcher import build_config as shared_build_config
from tasks.terminus2opt_common.launcher import main as launch


def build_config(agent_config, environment, **kwargs):
    """Build the Harbor JobConfig for terminus2opt_task_n."""
    return shared_build_config(SPEC, agent_config, environment, **kwargs)


@configured_entry
def main(argv=None):
    return launch(SPEC, argv, runner=run_harbor)


if __name__ == "__main__":
    raise SystemExit(main())
