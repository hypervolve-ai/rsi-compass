#!/usr/bin/env python3
"""Run `scale_rsi_multilingual_tokenizer_design_fixed_budget` (Pre-training: `multilingual-
tokenizer-design-fixed-budget`) via Harbor."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))

from infra.env_config import configured_entry
from infra.task_launcher import run_harbor
from tasks.scale_rsi_bench.common.launcher import build_config as shared_build_config
from tasks.scale_rsi_bench.common.launcher import main as launch
from tasks.scale_rsi_bench.common.spec import spec_for

SPEC = spec_for("scale_rsi_multilingual_tokenizer_design_fixed_budget")
ENVIRONMENT_IMPORT_PATH = "tasks.scale_rsi_bench.multilingual_tokenizer_design_fixed_budget.environment:ScaleRsiEnvironment"
TASK_MIXIN_IMPORT_PATH = (
    "tasks.scale_rsi_bench.multilingual_tokenizer_design_fixed_budget.environment:ScaleRsiTaskMixin"
)


def build_config(
    environment,
    agent_config,
    gpu_devices=None,
    assets=None,
    *,
    env_import_path=None,
    env_backend=None,
    env_kwargs=None,
):
    return shared_build_config(
        SPEC,
        environment,
        agent_config,
        environment_import_path=ENVIRONMENT_IMPORT_PATH,
        task_mixin_import_path=TASK_MIXIN_IMPORT_PATH,
        gpu_devices=gpu_devices,
        assets=assets,
        env_import_path=env_import_path,
        env_backend=env_backend,
        env_kwargs=env_kwargs,
    )


@configured_entry
def main(argv=None):
    return launch(
        SPEC,
        argv,
        environment_import_path=ENVIRONMENT_IMPORT_PATH,
        task_mixin_import_path=TASK_MIXIN_IMPORT_PATH,
        runner=run_harbor,
    )


if __name__ == "__main__":
    raise SystemExit(main())
