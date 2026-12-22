"""Evaluate a fixed JEV checkpoint or retry failed scoring within its original deadline."""

from pathlib import Path

from infra.env_config import configured_entry
from infra.evaluation import run_evaluation
from infra.verifier_recovery import original_mount_sources, recover
from tasks.jev_rsi_common.regrading import (
    main as shared_main,
    recovery_gpu_devices,
    recovery_options as shared_recovery_options,
    regrade as shared_regrade,
)
from tasks.jev_rsi_task_b.environment import JEVEnvironment, JEVTaskMixin
from tasks.jev_rsi_task_b.tests.grade import hashes

ROOT = Path(__file__).resolve().parent
JOBS_DIR = "jobs/jev_rsi_task_b"


def recovery_options(trial, config):
    return shared_recovery_options(ROOT, trial, config, mount_sources_fn=original_mount_sources)


async def regrade(
    model,
    job_name,
    hours,
    gpus=None,
    gpu_devices=None,
    *,
    environment_class=None,
    env_kwargs=None,
):
    # `run_evaluation` and `JEVEnvironment` are looked up at call time so tests can substitute them.
    await shared_regrade(
        ROOT,
        model,
        job_name,
        hours,
        jobs_dir=JOBS_DIR,
        environment_class=environment_class or JEVEnvironment,
        gpus=gpus,
        gpu_devices=gpu_devices,
        env_kwargs=env_kwargs,
        evaluator=run_evaluation,
    )


@configured_entry
def main(argv=None):
    return shared_main(
        ROOT,
        argv,
        environment_class=JEVEnvironment,
        task_mixin=JEVTaskMixin,
        hashes_fn=hashes,
        recovery_options_fn=recovery_options,
        regrade_fn=regrade,
        recover_fn=recover,
        description=__doc__,
    )


__all__ = [
    "ROOT",
    "main",
    "original_mount_sources",
    "recover",
    "recovery_gpu_devices",
    "recovery_options",
    "regrade",
    "run_evaluation",
]
