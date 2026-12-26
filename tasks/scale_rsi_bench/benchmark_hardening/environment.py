"""Harbor environment adapter for `scale_rsi_benchmark_hardening`."""

from tasks.scale_rsi_bench.common.environment import (
    ScaleRsiEnvironment as _BaseEnvironment,
    ScaleRsiOptions,
    ScaleRsiTaskMixin as _BaseTaskMixin,
    ScaleRsiTaskOptions,
)
from tasks.scale_rsi_bench.common.spec import spec_for

SPEC = spec_for("scale_rsi_benchmark_hardening")


class ScaleRsiTaskMixin(_BaseTaskMixin):
    """Backend-agnostic phase runtime mixin for `scale_rsi_benchmark_hardening`."""

    SPEC = SPEC


class ScaleRsiEnvironment(ScaleRsiTaskMixin, _BaseEnvironment):
    """Task-owned Harbor Docker environment for `scale_rsi_benchmark_hardening`."""

    options_model = ScaleRsiOptions


__all__ = [
    "SPEC",
    "ScaleRsiEnvironment",
    "ScaleRsiOptions",
    "ScaleRsiTaskMixin",
    "ScaleRsiTaskOptions",
]
