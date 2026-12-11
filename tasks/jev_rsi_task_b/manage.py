"""Generate and verify the locked Harbor task files for JEV RSI Task B."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.task_sources import verify_sources
from tasks.jev_rsi_common.authoring import (
    TRAIN_RUNTIME,
    digest,
    generate as shared_generate,
    instruction as shared_instruction,
    manage_main,
    task_config as shared_task_config,
    write,
)

DEFAULT_CELL = 3
LABEL = "JEV RSI Task B"
CELLS = {
    "1": {
        "research_seconds": 3600,
        "evaluation_seconds": 10800,
        "research_gpus": 1,
        "evaluation_gpus": 1,
    },
    "3": {
        "research_seconds": 10800,
        "evaluation_seconds": 10800,
        "research_gpus": 1,
        "evaluation_gpus": 1,
    },
}


def instruction():
    return shared_instruction(ROOT)


def task_config():
    return shared_task_config(ROOT, CELLS, DEFAULT_CELL)


def generate(check=False):
    return shared_generate(ROOT, CELLS, DEFAULT_CELL, check=check)


def main(argv=None):
    return manage_main(
        ROOT,
        CELLS,
        DEFAULT_CELL,
        LABEL,
        argv,
        verify_sources_fn=verify_sources,
        description=__doc__,
    )


__all__ = [
    "CELLS",
    "DEFAULT_CELL",
    "ROOT",
    "TRAIN_RUNTIME",
    "digest",
    "generate",
    "instruction",
    "main",
    "task_config",
    "verify_sources",
    "write",
]


if __name__ == "__main__":
    main()
