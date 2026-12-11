"""Harbor Docker environment adapter for terminus2opt_task_n."""

from __future__ import annotations

from tasks.terminus2opt_common.environment import Terminus2OptEnvironment

from .spec import SPEC


class TaskEnvironment(Terminus2OptEnvironment):
    SPEC = SPEC
