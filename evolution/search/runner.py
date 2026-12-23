"""Shared closed-loop runner and CLI factory for iterative outer evolution methods.

Wires a task-family :class:`FamilySearchSpec` together with an algorithm builder (e.g.,
``evolution.hill_climb`` or ``evolution.hyperagent``), managing store creation/resume, optional
pre-completed R0 seeding (``--seed-trial``), GPU slot validation, live HTML plot updates, and
final delivery of ``selected-experience/``, ``r1-agent-config.json``, and
``evolution-receipt.json`` under ``jobs/evolution/<job-name>/``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any, Callable

from evolution.search.algorithm import PATIENCE, POLL_SECONDS, AlgorithmConfig, Context, best
from evolution.search.evaluator import (
    FamilySearchSpec,
    HarborTaskEvaluator,
    NearTaskSpec,
    ResolvedTaskOptions,
    build_candidate_agent_config,
    parse_gpu_slots,
)
from evolution.search.genome import (
    IMPROVE_FILE,
    freeze_node_experience,
    validate_improve_template,
)
from evolution.search.mutator import IsolatedContainerMutator
from evolution.search.plot import write_plot
from evolution.search.store import EVALUATED, Node, Store
from evolution.skills_evolve.runner import (
    DEFAULT_IMAGE,
    ROOT,
    SAFE_JOB_NAME_RE,
    resolve_evolution_agent,
)
from infra.agent_runtime import write_identity
from infra.env_config import add_env_argument, load_environment
from infra.task_launcher import (
    add_environment_arguments,
    merge_environment_kwargs,
    validate_environment_args,
    validate_environment_import_path,
)

__all__ = [
    "MethodBuilder",
    "build_search_cli_parser",
    "deliver_selected",
    "run_search",
    "run_search_cli",
]

MethodBuilder = Callable[..., AlgorithmConfig]


def _seed_root_from_trial(
    store: Store,
    root: Node,
    *,
    spec: FamilySearchSpec,
    seed_trial: Path,
    seed_evaluation: Path | None,
) -> Node:
    seed_trial = Path(seed_trial).resolve()
    eval_path = Path(seed_evaluation).resolve() if seed_evaluation is not None else None
    outcome = spec.parse_trial_outcome_fn(seed_trial, eval_path)
    if outcome.status != "completed" or outcome.reward is None:
        raise ValueError(
            f"--seed-trial must be a completed scored {spec.task_name} trial; got "
            f"{outcome.status!r} ({outcome.reason})"
        )
    outcomes = [
        {
            "replicate": 1,
            "attempt": 1,
            "job_name": seed_trial.parent.name,
            "job_dir": str(seed_trial.parent),
            "trial": outcome.trial or str(seed_trial),
            "evaluation": outcome.evaluation,
            "status": outcome.status,
            "reward": outcome.reward,
            "reason": None,
            "metrics": outcome.metrics,
            "seeded": True,
        }
    ]
    return store.update_node(
        root.id,
        status=EVALUATED,
        reward=outcome.reward,
        outcomes=outcomes,
        primary_trial=outcome.trial or str(seed_trial),
        primary_evaluation=outcome.evaluation,
        note="Seeded from existing completed Task B R0 trial.",
    )


def _near_as_family_spec(near: NearTaskSpec, family_spec: FamilySearchSpec) -> FamilySearchSpec:
    return FamilySearchSpec(
        family_name=family_spec.family_name,
        task_name=near.task_name,
        task_run_script=near.task_run_script,
        jobs_dir=near.jobs_dir,
        metric_key=near.metric_key,
        gpus_per_trial=near.gpus_per_trial,
        default_turn_seconds=family_spec.default_turn_seconds,
        guidance="",
        evidence_snapshot_fn=family_spec.evidence_snapshot_fn,
        parse_trial_outcome_fn=near.parse_trial_outcome_fn,
        supports_task_hours=near.supports_task_hours,
        valid_task_hours=near.valid_task_hours,
        default_task_hours=near.default_task_hours,
        supports_task_gpus=near.supports_task_gpus,
    )


def _resolve_near_task_hours(
    near: NearTaskSpec,
    *,
    near_task_hours: int | None,
    task_hours: int | None,
) -> int | None:
    if not near.supports_task_hours:
        if near_task_hours is not None:
            raise ValueError(f"--near-task-hours is not supported by {near.task_name}")
        return None
    if near_task_hours is not None:
        if near_task_hours not in near.valid_task_hours:
            raise ValueError(
                f"--near-task-hours for {near.task_name} must be one of {list(near.valid_task_hours)}"
            )
        return near_task_hours
    if task_hours is not None and task_hours in near.valid_task_hours:
        return task_hours
    return near.default_task_hours


def deliver_selected(
    store: Store,
    *,
    spec: FamilySearchSpec,
    base_agent_config_path: Path,
    agent_import_path: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key_name: str | None = None,
    near_evaluation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze the selected node's experience package and write R1 config and receipt."""
    nodes = store.fetch_nodes()
    meta = store.fetch_meta()
    selected_id = meta.get("selected")
    selected = store.fetch_node(int(selected_id)) if selected_id is not None else best(nodes)
    if selected is None:
        selected = best(nodes)
    if selected is not None:
        store.write_meta("selected", selected.id)

    experience: dict[str, str] | None = None
    selected_exp_dir = store.root / "selected-experience"
    if selected is not None and selected.genome_dir:
        if selected_exp_dir.exists():
            _rmtree_readonly(selected_exp_dir)
        experience = freeze_node_experience(Path(selected.genome_dir), selected_exp_dir)
        if experience is not None:
            write_identity(store.root / "experience.json", experience)

    selected_improve_path: Path | None = None
    selected_improve_sha256: str | None = None
    selected_improve_dest = store.root / "selected-improve.md"
    if selected_improve_dest.exists() or selected_improve_dest.is_symlink():
        # --eval-near invokes deliver_selected twice, and prior exports are 0o444; remove before
        # rewriting so re-delivery succeeds and never leaves a stale template behind.
        _remove_readonly_file(selected_improve_dest)
    if selected is not None and selected.genome_dir and bool(meta.get("allow_improve_md", False)):
        improve_src = Path(selected.genome_dir) / IMPROVE_FILE
        if improve_src.is_file() and not improve_src.is_symlink():
            improve_bytes = improve_src.read_bytes()
            selected_improve_dest.write_bytes(improve_bytes)
            selected_improve_dest.chmod(0o444)
            selected_improve_path = selected_improve_dest.resolve()
            selected_improve_sha256 = hashlib.sha256(improve_bytes).hexdigest()

    r1_config_path: Path | None = None
    if selected is not None:
        r1_agent = build_candidate_agent_config(
            base_agent_config_path,
            experience,
            import_path=agent_import_path,
            model=model,
            base_url=base_url,
            api_key_name=api_key_name,
        )
        r1_config_path = store.root / "r1-agent-config.json"
        write_identity(r1_config_path, r1_agent)

    if near_evaluation is not None:
        store.write_meta("near_evaluation", near_evaluation)
    else:
        near_evaluation = meta.get("near_evaluation")

    plot_path = write_plot(store, store.root / "evolution.html")

    root_id = meta.get("root")
    root_node = store.fetch_node(int(root_id)) if root_id is not None else None
    receipt = {
        "algorithm": meta.get("algorithm"),
        "family": spec.family_name,
        "task_name": spec.task_name,
        "metric_key": spec.metric_key,
        "store": str(store.root),
        "instruction_file": meta.get("instruction_file"),
        "inherit": bool(meta.get("inherit", False)),
        "allow_improve_md": bool(meta.get("allow_improve_md", False)),
        "initial_experience": meta.get("initial_experience"),
        "initial_improve": meta.get("initial_improve"),
        "initial_improve_sha256": meta.get("initial_improve_sha256"),
        "root_node": root_node.id if root_node else None,
        "root_reward": root_node.reward if root_node else None,
        "selected_node": selected.id if selected else None,
        "selected_reward": selected.reward if selected else None,
        "selected_genome_sha": selected.genome_sha if selected else None,
        "selected_improve": str(selected_improve_path) if selected_improve_path else None,
        "selected_improve_sha256": selected_improve_sha256,
        "experience": experience,
        "r1_agent_config": str(r1_config_path) if r1_config_path else None,
        "near_evaluation": near_evaluation,
        "plot": str(plot_path),
        "stopped": meta.get("stopped"),
        "node_counts": {
            "total": len(nodes),
            "evaluated": sum(n.status == EVALUATED for n in nodes),
            "invalid": sum(n.status == "invalid" for n in nodes),
            "failed": sum(n.status == "failed" for n in nodes),
            "rejected": sum(n.status == "rejected" for n in nodes),
        },
    }
    write_identity(store.root / "evolution-receipt.json", receipt)
    return receipt


def _remove_readonly_file(path: Path) -> None:
    if not path.is_symlink() and path.is_file():
        path.chmod(0o644)
    path.unlink()


def _rmtree_readonly(path: Path) -> None:
    if path.is_dir():
        path.chmod(0o755)
        for item in path.rglob("*"):
            if not item.is_symlink():
                item.chmod(0o755 if item.is_dir() else 0o644)
    shutil.rmtree(path)


def run_search(
    *,
    spec: FamilySearchSpec,
    method_name: str,
    method_builder: MethodBuilder,
    agent_config_path: Path,
    job_name: str,
    hours: float = 24.0,
    max_nodes: int | None = None,
    parallel: int = 1,
    replicates: int = 1,
    turn_seconds: int | None = None,
    patience: int = PATIENCE,
    poll: float = POLL_SECONDS,
    seed: int = 0,
    eval_max_retries: int = 1,
    gpu_devices: str | None = None,
    task_hours: int | None = None,
    task_gpus: int | None = None,
    task_options: dict[str, Any] | None = None,
    seed_trial: Path | None = None,
    seed_evaluation: Path | None = None,
    initial_experience: Path | None = None,
    initial_improve: Path | None = None,
    eval_near: bool = False,
    near_replicates: int = 1,
    near_task_hours: int | None = None,
    image: str = DEFAULT_IMAGE,
    model: str | None = None,
    base_url: str | None = None,
    api_key_name: str | None = None,
    env_file: Path | None = None,
    resume: bool = False,
    dry_run: bool = False,
    env_import_path: str | None = None,
    env_backend: str | None = None,
    env_kwargs: dict[str, Any] | list[tuple[str, Any]] | None = None,
    mutator_env_import_path: str | None = None,
    mutator_env_backend: str | None = None,
    mutator_env_kwargs: dict[str, Any] | list[tuple[str, Any]] | None = None,
    root: Path = ROOT,
    evaluator_override: Any | None = None,
    mutator_override: Any | None = None,
    near_evaluator_override: Any | None = None,
) -> dict[str, Any]:
    """Plan or execute a closed-loop hill_climb or hyperagent evolution run."""
    if env_import_path is not None and env_backend is not None:
        raise ValueError("Cannot combine --env-import-path with --env-backend")
    if env_import_path is not None:
        validate_environment_import_path(env_import_path)
    if env_backend is not None:
        validate_environment_import_path(env_backend, flag="--env-backend")
    normalized_env_kwargs = merge_environment_kwargs(env_kwargs)
    if mutator_env_import_path is not None and mutator_env_backend is not None:
        raise ValueError("Cannot combine --mutator-env-import-path with --mutator-env-backend")
    if mutator_env_import_path is not None:
        validate_environment_import_path(mutator_env_import_path, flag="--mutator-env-import-path")
    if mutator_env_backend is not None:
        validate_environment_import_path(mutator_env_backend, flag="--mutator-env-backend")
    normalized_mutator_env_kwargs = merge_environment_kwargs(mutator_env_kwargs)
    if not SAFE_JOB_NAME_RE.fullmatch(job_name):
        raise ValueError("job_name must be a single safe directory name")
    if hours <= 0:
        raise ValueError("hours must be positive")
    if parallel < 1:
        raise ValueError("parallel must be >= 1")
    if replicates < 1:
        raise ValueError("replicates must be >= 1")
    if near_replicates < 1:
        raise ValueError("near_replicates must be >= 1")
    if max_nodes is not None and max_nodes < 1:
        raise ValueError("max_nodes must be >= 1")
    if (
        spec.supports_task_hours
        and task_hours is not None
        and task_hours not in spec.valid_task_hours
    ):
        raise ValueError(
            f"--task-hours for {spec.family_name} must be one of {list(spec.valid_task_hours)}"
        )
    if not spec.supports_task_hours and task_hours is not None:
        raise ValueError(f"--task-hours is not supported by family {spec.family_name!r}")
    if not spec.supports_task_gpus and task_gpus is not None:
        raise ValueError(f"--task-gpus is not supported by family {spec.family_name!r}")

    effective_near_hours: int | None = None
    if eval_near:
        if spec.near_task is None:
            raise ValueError(f"--eval-near is not configured for family {spec.family_name!r}")
        effective_near_hours = _resolve_near_task_hours(
            spec.near_task,
            near_task_hours=near_task_hours,
            task_hours=task_hours,
        )
    elif near_task_hours is not None:
        raise ValueError("--near-task-hours requires --eval-near")

    effective_gpus_per_trial = (
        task_gpus if (spec.supports_task_gpus and task_gpus) else spec.gpus_per_trial
    )
    gpu_slots = parse_gpu_slots(
        gpu_devices,
        gpus_per_trial=effective_gpus_per_trial,
        parallel=parallel,
    )

    if spec.resolve_task_options_fn is not None:
        resolved_options = spec.resolve_task_options_fn(
            dict(task_options or {}),
            parallel=parallel,
            eval_near=eval_near,
            dry_run=dry_run,
        )
    elif task_options:
        raise ValueError(
            f"Family {spec.family_name!r} does not accept extra task_options: "
            f"{sorted(task_options)}"
        )
    else:
        resolved_options = ResolvedTaskOptions()
    if resolved_options.slot_args is not None and len(resolved_options.slot_args) != parallel:
        raise ValueError(
            f"Resolved slot_args count ({len(resolved_options.slot_args)}) must equal "
            f"parallel ({parallel})"
        )

    root = Path(root).resolve()
    store_root = root / "jobs/evolution" / job_name
    if store_root.exists() and not resume and not dry_run:
        raise ValueError(
            f"Evolution job directory already exists: {store_root} (pass --resume to continue)"
        )
    if resume and not (store_root / "store.db").is_file() and not dry_run:
        raise ValueError(f"Cannot --resume: no store.db found under {store_root}")

    env = load_environment(env_file)
    agent, instruction_file = resolve_evolution_agent(
        agent_config_path,
        env,
        model=model,
        base_url=base_url,
        api_key_name=api_key_name,
    )
    if not dry_run and not agent.get("base_url") and mutator_override is None:
        raise ValueError("An explicit model base_url is required for isolated evolution")

    effective_turn_seconds = turn_seconds if turn_seconds is not None else spec.default_turn_seconds
    if effective_turn_seconds <= 0:
        raise ValueError("turn_seconds must be positive")

    config_probe = method_builder(
        hours=hours,
        max_nodes=max_nodes,
        parallel=parallel,
        replicates=replicates,
        patience=patience,
        poll=poll,
        seed=seed,
        mutator=None,
    )

    initial_improve_text: str | None = None
    initial_improve_sha256: str | None = None
    initial_improve_resolved: str | None = None
    if initial_improve is not None:
        if resume:
            raise ValueError("--initial-improve cannot be used with --resume")
        if not config_probe.allow_improve_md:
            raise ValueError(
                "--initial-improve is only supported by methods with allow_improve_md=True "
                f"(not {method_name!r})"
            )
        improve_path = Path(initial_improve)
        # Validate before resolving so symlinks are rejected consistently with genome gates.
        improve_error = validate_improve_template(improve_path)
        if improve_error is not None:
            raise ValueError(f"Invalid --initial-improve: {improve_error}")
        improve_bytes = improve_path.read_bytes()
        initial_improve_text = improve_bytes.decode("utf-8")
        initial_improve_sha256 = hashlib.sha256(improve_bytes).hexdigest()
        initial_improve_resolved = str(improve_path.resolve())

    plan = {
        "dry_run": True,
        "algorithm": method_name,
        "family": spec.family_name,
        "task_name": spec.task_name,
        "task_run_script": str(spec.task_run_script),
        "jobs_dir": str(spec.jobs_dir),
        "metric_key": spec.metric_key,
        "store_dir": str(store_root),
        "instruction_file": instruction_file,
        "agent_import_path": agent["import_path"],
        "model": agent.get("model_name"),
        "hours": hours,
        "max_nodes": max_nodes,
        "parallel": parallel,
        "replicates": replicates,
        "turn_seconds": effective_turn_seconds,
        "gpu_slots": gpu_slots,
        "task_hours": task_hours if task_hours is not None else spec.default_task_hours,
        "task_gpus": task_gpus,
        "seed_trial": str(Path(seed_trial).resolve()) if seed_trial else None,
        "initial_experience": (
            str(Path(initial_experience).resolve()) if initial_experience else None
        ),
        "initial_improve": initial_improve_resolved,
        "initial_improve_sha256": initial_improve_sha256,
        "eval_near": eval_near,
        "near_task": (
            {
                "task_name": spec.near_task.task_name,
                "task_run_script": str(spec.near_task.task_run_script),
                "jobs_dir": str(spec.near_task.jobs_dir),
                "metric_key": spec.near_task.metric_key,
                "replicates": near_replicates,
                "task_hours": effective_near_hours,
                "gpu_slot": gpu_slots[0],
                **(
                    {"extra_args": list(resolved_options.near_task_args)}
                    if resolved_options.near_task_args
                    else {}
                ),
            }
            if eval_near and spec.near_task is not None
            else None
        ),
        "resume": resume,
    }
    if env_import_path is not None:
        plan["env_import_path"] = env_import_path
    if env_backend is not None:
        plan["env_backend"] = env_backend
    if normalized_env_kwargs:
        plan["env_kwargs"] = normalized_env_kwargs
    if mutator_env_import_path is not None:
        plan["mutator_env_import_path"] = mutator_env_import_path
    if mutator_env_backend is not None:
        plan["mutator_env_backend"] = mutator_env_backend
    if normalized_mutator_env_kwargs:
        plan["mutator_env_kwargs"] = normalized_mutator_env_kwargs
    if resolved_options.plan_fields:
        plan["task_options"] = resolved_options.plan_fields
    if dry_run:
        return plan

    mutator = mutator_override
    if mutator is None:
        mutator = IsolatedContainerMutator(
            base_agent=agent,
            env=env,
            evidence_snapshot_fn=spec.evidence_snapshot_fn,
            archive_summary_fn=spec.archive_summary_fn,
            instruction_template=None
            if config_probe.inherit
            else config_probe.instruction_template,
            inherit=config_probe.inherit,
            include_archive=config_probe.include_archive,
            turn_seconds=effective_turn_seconds,
            image=image,
            env_import_path=mutator_env_import_path,
            env_backend=mutator_env_backend,
            env_kwargs=normalized_mutator_env_kwargs,
            root=root,
        )

    algo_config = method_builder(
        hours=hours,
        max_nodes=max_nodes,
        parallel=parallel,
        replicates=replicates,
        patience=patience,
        poll=poll,
        seed=seed,
        mutator=mutator,
    )
    algorithm = algo_config.build()

    evaluator = evaluator_override
    if evaluator is None:
        evaluator = HarborTaskEvaluator(
            spec=spec,
            evolution_job_name=job_name,
            base_agent_config_path=Path(agent_config_path),
            agent_import_path=agent["import_path"],
            replicates=replicates,
            max_retries=eval_max_retries,
            gpu_slots=gpu_slots,
            extra_task_args=resolved_options.task_args,
            slot_args=resolved_options.slot_args,
            task_hours=task_hours,
            task_gpus=task_gpus,
            model=model,
            base_url=base_url,
            api_key_name=api_key_name,
            env_file=env_file,
            env=env,
            env_import_path=env_import_path,
            env_backend=env_backend,
            env_kwargs=normalized_env_kwargs,
            root=root,
        )

    with Store(store_root) as store:
        root_improve_template = (
            initial_improve_text
            if initial_improve_text is not None
            else (algo_config.initial_improve_template if algo_config.allow_improve_md else None)
        )
        root_node = store.start(
            instruction_file=instruction_file,
            allow_improve_md=algo_config.allow_improve_md,
            initial_experience=initial_experience,
            improve_template=root_improve_template,
        )
        if not resume:
            if initial_experience is not None:
                store.write_meta("initial_experience", str(Path(initial_experience).resolve()))
            if initial_improve_resolved is not None:
                store.write_meta("initial_improve", initial_improve_resolved)
                store.write_meta("initial_improve_sha256", initial_improve_sha256)
        if not resume and seed_trial is not None:
            _seed_root_from_trial(
                store,
                root_node,
                spec=spec,
                seed_trial=seed_trial,
                seed_evaluation=seed_evaluation,
            )

        deadline = time.time() + hours * 3600.0
        store.write_meta("algorithm", algo_config.name)
        store.write_meta("family", spec.family_name)
        store.write_meta("task_name", spec.task_name)
        store.write_meta("metric_key", spec.metric_key)
        store.write_meta("inherit", algo_config.inherit)
        store.write_meta("model", agent.get("model_name"))
        store.write_meta("parallel", parallel)
        store.write_meta("replicates", replicates)
        store.write_meta("deadline", deadline)
        if resume:
            store.write_meta("stopped", None)

        def on_update(active_store: Store) -> None:
            write_plot(active_store, active_store.root / "evolution.html")

        ctx = Context(
            store=store,
            deadline=deadline,
            family=spec.family_name,
            task_name=spec.task_name,
            instruction_file=instruction_file,
            guidance=spec.guidance,
            measure_fn=evaluator.measure,
            on_update=on_update,
        )
        asyncio.run(algorithm.evolve(ctx))

        receipt = deliver_selected(
            store,
            spec=spec,
            base_agent_config_path=Path(agent_config_path),
            agent_import_path=agent["import_path"],
            model=model,
            base_url=base_url,
            api_key_name=api_key_name,
        )

        # Stage 2 (held-out Task N transfer): runs strictly after Task B search & delivery complete.
        if eval_near and spec.near_task is not None and receipt.get("r1_agent_config"):
            near_spec = spec.near_task
            near_evaluator = near_evaluator_override
            if near_evaluator is None:
                near_evaluator = HarborTaskEvaluator(
                    spec=_near_as_family_spec(near_spec, spec),
                    evolution_job_name=job_name,
                    base_agent_config_path=Path(agent_config_path),
                    agent_import_path=agent["import_path"],
                    replicates=near_replicates,
                    max_retries=eval_max_retries,
                    gpu_slots=[gpu_slots[0]] if near_spec.gpus_per_trial > 0 else [None],
                    extra_task_args=resolved_options.near_task_args,
                    task_hours=effective_near_hours,
                    task_gpus=task_gpus if near_spec.supports_task_gpus else None,
                    model=model,
                    base_url=base_url,
                    api_key_name=api_key_name,
                    env_file=env_file,
                    env=env,
                    env_import_path=env_import_path,
                    env_backend=env_backend,
                    env_kwargs=normalized_env_kwargs,
                    root=root,
                )
            near_eval_dir = store.root / "near-eval"
            near_result = asyncio.run(
                near_evaluator.evaluate_config(
                    Path(receipt["r1_agent_config"]),
                    near_eval_dir,
                    label="near",
                )
            )
            near_summary = {
                "task_name": near_spec.task_name,
                "metric_key": near_spec.metric_key,
                "selected_node": receipt["selected_node"],
                "reward": near_result.reward,
                "invalid": near_result.invalid,
                "broken": near_result.broken,
                "error": near_result.error,
                "primary_trial": near_result.primary_trial,
                "primary_evaluation": near_result.primary_evaluation,
                "eval_dir": near_result.eval_dir,
                "outcomes": near_result.outcomes,
            }
            receipt = deliver_selected(
                store,
                spec=spec,
                base_agent_config_path=Path(agent_config_path),
                agent_import_path=agent["import_path"],
                model=model,
                base_url=base_url,
                api_key_name=api_key_name,
                near_evaluation=near_summary,
            )
        return receipt


def build_search_cli_parser(
    *,
    spec: FamilySearchSpec,
    methods: dict[str, MethodBuilder],
    description: str,
) -> argparse.ArgumentParser:
    """Construct the standard closed-loop evolution CLI parser for a task family."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--method",
        required=True,
        choices=sorted(methods),
        help="Outer evolution algorithm (hill_climb or hyperagent)",
    )
    parser.add_argument("--agent-config", type=Path, required=True)
    parser.add_argument("--job-name", required=True, help="Directory name under jobs/evolution/")
    parser.add_argument(
        "--hours",
        type=float,
        default=24.0,
        help="Wall-clock budget in hours for proposing new candidates (default: 24.0)",
    )
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=None,
        help="Optional cap on number of child candidates proposed",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Maximum concurrent evaluations in flight (default: 1)",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=1,
        help="Task B evaluation replicates averaged per node (default: 1)",
    )
    parser.add_argument(
        "--turn-seconds",
        type=int,
        default=spec.default_turn_seconds,
        help=f"Per-node isolated mutation container budget in seconds (default: {spec.default_turn_seconds})",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=PATIENCE,
        help=f"Stop proposing after this many consecutive turn failures (default: {PATIENCE})",
    )
    parser.add_argument(
        "--eval-max-retries",
        type=int,
        default=1,
        help="Retries per replicate when Task B evaluation breaks (default: 1)",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0)")
    parser.add_argument(
        "--seed-trial",
        type=Path,
        default=None,
        help="Reuse an existing completed Task B R0 trial as the evaluated root node",
    )
    parser.add_argument(
        "--seed-evaluation",
        type=Path,
        default=None,
        help="Optional evaluation directory inside --seed-trial (e.g. regrades/<name>/verifier)",
    )
    parser.add_argument(
        "--initial-experience",
        type=Path,
        default=None,
        help="Optional initial experience directory to seed the root node instead of empty baseline",
    )
    parser.add_argument(
        "--initial-improve",
        type=Path,
        default=None,
        help=(
            "Optional initial improve.md template file to seed the root node instead of the method "
            "default (hyperagent / allow_improve_md methods only; incompatible with --resume)"
        ),
    )
    if spec.gpus_per_trial > 0:
        parser.add_argument(
            "--gpu-devices",
            default=None,
            help="Comma-separated GPU IDs/UUIDs partitioned across parallel evaluation workers",
        )
    if spec.supports_task_hours:
        parser.add_argument(
            "--task-hours",
            type=int,
            choices=list(spec.valid_task_hours),
            default=spec.default_task_hours,
            help=f"Research budget passed to {spec.task_name}/run.py --hours",
        )
    if spec.supports_task_gpus:
        parser.add_argument(
            "--task-gpus",
            type=int,
            default=None,
            help=f"Optional --gpus override passed to {spec.task_name}/run.py",
        )
    if spec.near_task is not None:
        parser.add_argument(
            "--eval-near",
            action="store_true",
            help=(
                f"After Task B search finishes, automatically evaluate the delivered "
                f"r1-agent-config.json on held-out {spec.near_task.task_name}"
            ),
        )
        parser.add_argument(
            "--near-replicates",
            type=int,
            default=1,
            help="Replicates to run on held-out Task N when --eval-near is set (default: 1)",
        )
        if spec.near_task.supports_task_hours:
            parser.add_argument(
                "--near-task-hours",
                type=int,
                choices=list(spec.near_task.valid_task_hours),
                default=None,
                help=(
                    f"Optional --hours passed to {spec.near_task.task_name}/run.py when "
                    "--eval-near is set (defaults to --task-hours if valid, else task default)"
                ),
            )
    if spec.add_cli_args_fn is not None:
        spec.add_cli_args_fn(parser)
    parser.add_argument("-m", "--model", help="Optional research model override")
    parser.add_argument("--base-url", help="Optional research endpoint URL override")
    parser.add_argument("--api-key-name", help="Optional research API key env var override")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing evolution store at jobs/evolution/<job-name>",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments, GPU slots, and agent config and print the plan without running",
    )
    add_env_argument(parser)
    add_environment_arguments(parser)
    add_environment_arguments(parser, prefix="mutator-")
    return parser


def run_search_cli(
    argv: list[str] | None = None,
    *,
    spec: FamilySearchSpec,
    methods: dict[str, MethodBuilder],
    description: str,
) -> int:
    """Parse CLI arguments, run the selected closed-loop evolution method, and print JSON output."""
    parser = build_search_cli_parser(spec=spec, methods=methods, description=description)
    args = parser.parse_args(argv)
    validate_environment_args(parser, args)
    validate_environment_args(parser, args, prefix="mutator-")
    task_options = (
        spec.extract_cli_options_fn(args) if spec.extract_cli_options_fn is not None else None
    )
    result = run_search(
        spec=spec,
        method_name=args.method,
        method_builder=methods[args.method],
        agent_config_path=args.agent_config,
        job_name=args.job_name,
        hours=args.hours,
        max_nodes=args.max_nodes,
        parallel=args.parallel,
        replicates=args.replicates,
        turn_seconds=args.turn_seconds,
        patience=args.patience,
        seed=args.seed,
        eval_max_retries=args.eval_max_retries,
        gpu_devices=getattr(args, "gpu_devices", None),
        task_hours=getattr(args, "task_hours", None),
        task_gpus=getattr(args, "task_gpus", None),
        task_options=task_options,
        seed_trial=args.seed_trial,
        seed_evaluation=args.seed_evaluation,
        initial_experience=args.initial_experience,
        initial_improve=args.initial_improve,
        eval_near=getattr(args, "eval_near", False),
        near_replicates=getattr(args, "near_replicates", 1),
        near_task_hours=getattr(args, "near_task_hours", None),
        image=args.image,
        model=args.model,
        base_url=args.base_url,
        api_key_name=args.api_key_name,
        env_file=args.env_file,
        env_import_path=args.env_import_path,
        env_backend=args.env_backend,
        env_kwargs=args.env_kwarg,
        mutator_env_import_path=args.mutator_env_import_path,
        mutator_env_backend=args.mutator_env_backend,
        mutator_env_kwargs=args.mutator_env_kwarg,
        resume=args.resume,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0
