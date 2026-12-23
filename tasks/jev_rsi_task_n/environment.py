"""JEV phase visibility and GPU cells on Harbor's isolated artifact lifecycle."""

from pathlib import Path

from tasks.jev_rsi_common.environment import (
    JEVEnvironment as _SharedJEVEnvironment,
    JEVOptions,
    JEVTaskMixin,
    JEVTaskOptions,
    RecoveryResources,
    cell as shared_cell,
    runtime_config as shared_runtime_config,
)

ROOT = Path(__file__).resolve().parent


def runtime_config(task=None):
    return shared_runtime_config(task or ROOT)


def cell(hours, gpus=None, *, task=None):
    return shared_cell(hours, gpus, task=task or ROOT)


class JEVEnvironment(_SharedJEVEnvironment):
    """Task-owned Harbor Docker environment for jev_rsi_task_n."""


__all__ = [
    "JEVEnvironment",
    "JEVOptions",
    "JEVTaskMixin",
    "JEVTaskOptions",
    "ROOT",
    "RecoveryResources",
    "cell",
    "runtime_config",
]
