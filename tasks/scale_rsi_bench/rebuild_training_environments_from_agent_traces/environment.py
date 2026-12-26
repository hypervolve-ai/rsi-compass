"""Harbor environment adapter for `scale_rsi_rebuild_training_environments_from_agent_traces`."""

from tasks.scale_rsi_bench.common.environment import (
    ScaleRsiEnvironment as _BaseEnvironment,
    ScaleRsiOptions,
    ScaleRsiTaskMixin as _BaseTaskMixin,
    ScaleRsiTaskOptions,
)
from tasks.scale_rsi_bench.common.spec import spec_for

SPEC = spec_for("scale_rsi_rebuild_training_environments_from_agent_traces")


class ScaleRsiTaskMixin(_BaseTaskMixin):
    """Backend-agnostic phase runtime mixin for
    `scale_rsi_rebuild_training_environments_from_agent_traces`."""

    SPEC = SPEC


class ScaleRsiEnvironment(ScaleRsiTaskMixin, _BaseEnvironment):
    """Task-owned Harbor Docker environment for
    `scale_rsi_rebuild_training_environments_from_agent_traces`."""

    options_model = ScaleRsiOptions


__all__ = [
    "SPEC",
    "ScaleRsiEnvironment",
    "ScaleRsiOptions",
    "ScaleRsiTaskMixin",
    "ScaleRsiTaskOptions",
]
