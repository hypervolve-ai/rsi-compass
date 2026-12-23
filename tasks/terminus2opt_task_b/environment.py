"""Harbor Docker environment adapter for terminus2opt_task_b."""

from __future__ import annotations

from tasks.terminus2opt_common.environment import (
    Terminus2OptEnvironment,
    Terminus2OptTaskMixin,
    Terminus2OptTaskOptions,
)

from .spec import SPEC


class TaskMixin(Terminus2OptTaskMixin):
    SPEC = SPEC


class TaskEnvironment(TaskMixin, Terminus2OptEnvironment):
    SPEC = SPEC


__all__ = ["TaskEnvironment", "TaskMixin", "Terminus2OptTaskOptions"]
