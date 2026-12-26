# Scale RSI Bench Suite

This directory groups all **48 formal tasks** integrated from MIT-licensed
[Scale RSI Bench](https://github.com/scaleapi/rsi-benchmark) (`988ce13bacd3069206c1bc075d529a0f154ebd51`)
across 10 research domains alongside their shared runtime library (`common/`).

## Layout

- `tasks/scale_rsi_bench/common/`: shared task registry (`spec.py`, `specs_catalog.py`), asset
  staging (`assets.py`, `assets_extended.py`, `paths.py`), declarative container bootstrap
  (`bootstrap.py`, `container/`), Harbor environment adapter (`environment.py`), launcher
  (`launcher.py`), and package generator (`generate.py`).
- `tasks/scale_rsi_bench/<slug>/`: standalone Harbor 0.26 task package (`task.toml`, verbatim
  `instruction.md`, `UPSTREAM_LICENSE.txt`, `solution/solve.sh`, `environment/`, `tests/`,
  `provenance.json`, `environment.py`, `prepare_assets.py`, `run.py`, and `README.md`).

Logical task identifiers (`scale_rsi_<slug>`), formal job output directories
(`jobs/scale_rsi_<slug>/`), and prepared external asset directories
(`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_<slug>/`) remain unchanged.

## Quick Start

```bash
# Prepare or verify one task's external assets
uv run python tasks/scale_rsi_bench/online_feature_scheduling/prepare_assets.py
uv run python tasks/scale_rsi_bench/online_feature_scheduling/prepare_assets.py --verify-only

# Dry-run or launch with a caller-selected Harbor agent
uv run python tasks/scale_rsi_bench/online_feature_scheduling/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run
```

For architecture invariants, hardware/runtime requirements, and remote cluster image mapping, see:

- [Scale RSI Bench Integration Design](../../docs/design/scale-rsi-bench-integration.md)
- [Scale RSI Bench Development and Operations Guide](../../docs/dev/scale-rsi-bench.md)
