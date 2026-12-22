"""PTB mounts and runtime checks on the shared Harbor artifact lifecycle."""

from tasks.post_training_common.environment import (
    PTBEnvironment as _SharedPTBEnvironment,
    PTBOptions,
    PTBTaskMixin,
    PTBTaskOptions,
    shared_inputs,
)


class PTBEnvironment(_SharedPTBEnvironment):
    """Task-owned Harbor Docker environment for post_training_task_b."""


__all__ = [
    "PTBEnvironment",
    "PTBOptions",
    "PTBTaskMixin",
    "PTBTaskOptions",
    "shared_inputs",
]
