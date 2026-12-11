"""Recover a saved Terminus 2 session from the screened BioMysteryBench runs."""

import argparse
import ipaddress
import json
import math
import re
import runpy
import shutil
import tomllib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from harbor.models.trajectories.trajectory import Trajectory
from pydantic import BaseModel, Field, model_validator


ROOT = Path(__file__).resolve().parent
CHECKPOINT = "terminus-session.json"
PARSING_FEEDBACK = "Previous response had parsing errors:"


class TerminusSession(BaseModel):
    version: Literal[1] = 1
    session_id: str
    model: str
    format: Literal["chat", "trajectory"]
    turns_used: int = Field(ge=0)
    messages: list[dict[str, str]]
    last_observation: str

    @model_validator(mode="after")
    def validate_history(self):
        for i, message in enumerate(self.messages):
            if message.get("role") != ("user" if i % 2 == 0 else "assistant") or "content" not in message:
                raise ValueError("Expected alternating Terminus user and assistant messages")
        if len(self.messages) % 2:
            raise ValueError("Saved history must end at an assistant reply")
        return self


@dataclass(frozen=True)
class Continuation:
    state: TerminusSession
    workspace: Path
    answer: Path | None
    seconds_used: float
    seconds_left: float


def last_observation(step):
    results = step.observation.results if step.observation else []
    if len(results) != 1 or not isinstance(results[0].content, str):
        raise ValueError("Expected a single terminal observation in the Terminus turn")
    return results[0].content


def reconstruct_reply(step, observation):
    if not isinstance(step.message, str):
        raise ValueError("Expected a text response in the Terminus turn")
    if observation.startswith(PARSING_FEEDBACK):
        return step.message
    analysis, plan = step.message, ""
    if analysis.startswith("Plan: "):
        analysis, plan = "", analysis.removeprefix("Plan: ")
    elif analysis.startswith("Analysis: "):
        analysis, _, plan = analysis.removeprefix("Analysis: ").partition("\nPlan: ")
    elif analysis:
        # Raw-response trajectories already carry the exact reply.
        return analysis

    commands = []
    complete = False
    for tool in step.tool_calls or ():
        if tool.function_name == "bash_command":
            commands.append({key: tool.arguments[key] for key in ("keystrokes", "duration")})
        elif tool.function_name == "mark_task_complete":
            complete = True
        else:
            raise ValueError("Unexpected tool in Terminus trajectory")
    return json.dumps(
        {"analysis": analysis, "plan": plan, "commands": commands, "task_complete": complete},
        ensure_ascii=False,
    )


def restore_trajectory(path, turns_used):
    trajectory = Trajectory.model_validate_json(path.read_bytes())
    if trajectory.agent.name != "terminus-2":
        raise ValueError("Expected a Terminus 2 trajectory")
    messages = []
    pending_user = None
    completed = 0
    for step in trajectory.steps:
        if step.source == "user":
            if not isinstance(step.message, str):
                raise ValueError("Expected a text prompt in the Terminus trajectory")
            pending_user = step.message
        elif step.source == "system" and ((step.extra or {}).get("context_management") or {}).get("boundary") == "replace":
            messages.clear()
            pending_user = None
        elif step.source == "agent":
            if pending_user is None:
                raise ValueError("Missing prompt before a Terminus agent turn")
            observation = last_observation(step)
            messages.extend((
                {"role": "user", "content": pending_user},
                {"role": "assistant", "content": reconstruct_reply(step, observation)},
            ))
            pending_user = observation
            completed += 1
    if not completed or pending_user is None or completed > turns_used:
        raise ValueError("Incomplete or inconsistent Terminus trajectory")
    return TerminusSession(
        session_id=trajectory.session_id, model=trajectory.agent.model_name,
        format="trajectory", turns_used=turns_used, messages=messages,
        last_observation=pending_user,
    )


def read_session(result_path, result):
    agent_dir = result_path.parent / "agent"
    metadata = (result.get("agent_result") or {}).get("metadata") or {}
    used = metadata.get("total_turns_used", metadata.get("n_episodes"))
    if type(used) is not int or used < 0:
        raise ValueError("The original trial did not record its used turns")
    checkpoint = agent_dir / CHECKPOINT
    if checkpoint.is_file():
        state = TerminusSession.model_validate_json(checkpoint.read_bytes())
        if state.turns_used != used:
            raise ValueError("The checkpoint and original trial disagree on used turns")
        return state
    if metadata.get("resumed_from_session"):
        raise ValueError("A previously resumed trial requires its saved chat checkpoint")
    return restore_trajectory(agent_dir / "trajectory.json", used)


def select_sessions(baseline, source, config, allowed_cases, *, extra_seconds=3600, total_seconds=None):
    plans = {}
    counts = Counter()
    grades = source / "grades"
    previous = json.loads((source / "resume-plan.json").read_text()) if config["mode"] == "resume" else {}
    for case, (result_path, result) in baseline["read_trials"](source / "jobs/baseline").items():
        if case not in allowed_cases:
            raise ValueError("The source run includes a case outside the pinned screened benchmark")
        if baseline["target_content_filtered"](result):
            counts["filtered"] += 1
            continue
        if (result.get("exception_info") or {}).get("exception_type") != "AgentTimeoutError":
            continue
        grade_file = grades / f"{case}.json"
        grade = json.loads(grade_file.read_text()) if grade_file.is_file() else {}
        if grade.get("status") in (
            "target_content_filter_blocked", "judge_content_filter_blocked",
        ):
            counts["filtered"] += 1
            continue
        execution = result["agent_execution"]
        began = datetime.fromisoformat(execution["started_at"])
        ended = datetime.fromisoformat(execution["finished_at"])
        timeout = tomllib.loads((source / "tasks" / case / "task.toml").read_text())["agent"]["timeout_sec"]
        seconds_used = max(timeout, (ended - began).total_seconds())
        if previous:
            prior = previous[case].get("seconds_used")
            if prior is None and total_seconds is not None:
                raise ValueError(f"Missing cumulative time for {case}")
            seconds_used += prior or 0
        seconds_left = extra_seconds if total_seconds is None else math.floor((total_seconds - seconds_used) * 1000) / 1000
        if seconds_left <= 0:
            counts["time_limit_reached"] += 1
            continue
        state = read_session(result_path, result)
        if state.model.split("/")[-1] != config["model"]:
            raise ValueError(f"The saved model differs for {case}")
        if state.turns_used >= config["max_turns"]:
            counts["turn_limit_reached"] += 1
            continue
        workspace = Path(config["staging"]) / case
        if not workspace.is_dir():
            raise ValueError(f"The original workspace is missing for {case}")
        answer = result_path.parent / "artifacts/logs/artifacts/answer.txt"
        valid_answer = (
            answer.is_file() and not answer.is_symlink() and answer.stat().st_size <= 32768
            and answer.resolve().is_relative_to(result_path.parent.resolve())
        )
        plans[case] = Continuation(state, workspace, answer if valid_answer else None, seconds_used, seconds_left)
        counts[state.format] += 1
    return plans, counts


def prepare_tasks(baseline, run, source, plans, template, networks):
    task_dir = run / "tasks"
    states_dir = run / "resume-states"
    states_dir.mkdir(mode=0o700)
    manifest = {}
    for case, plan in plans.items():
        state_path = states_dir / f"{case}.json"
        baseline["write_json"](state_path, plan.state.model_dump())
        manifest[case] = {
            "state": str(state_path), "answer": str(plan.answer) if plan.answer else None,
            "seconds_used": plan.seconds_used, "seconds_left": plan.seconds_left,
        }
        task = task_dir / case
        (task / "environment").mkdir(parents=True)
        original = source / "tasks" / case
        shutil.copyfile(original / "instruction.md", task / "instruction.md")
        shutil.copyfile(original / "environment/Dockerfile", task / "environment/Dockerfile")
        new_task_toml, replaced = re.subn(
            r"(?m)^timeout_sec = [0-9.]+$", f"timeout_sec = {float(plan.seconds_left)}",
            (original / "task.toml").read_text(),
        )
        if replaced != 1:
            raise ValueError(f"Unexpected original agent limit for {case}")
        (task / "task.toml").write_text(new_task_toml)
        compose = baseline["task_compose"](template, plan.workspace, networks[case])
        baseline["write_json"](task / "environment/docker-compose.yaml", compose)
    path = run / "resume-plan.json"
    baseline["write_json"](path, manifest)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, help="Existing screened Terminus 2 run name")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate saved sessions without starting inference")
    mode.add_argument("--run-name", help="New continuation run name")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--extra-seconds", type=int, default=3600)
    budget.add_argument("--total-seconds", type=int, help="Total execution time including the source trial")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--network-block", type=ipaddress.IPv4Network)
    args = parser.parse_args()
    for name in filter(None, (args.source_run, args.run_name)):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{4,44}", name):
            parser.error("Use lowercase letters, digits and hyphens in run names")
    time_limit = args.total_seconds if args.total_seconds is not None else args.extra_seconds
    if min(time_limit, args.concurrency) < 1:
        parser.error("Time and concurrency must be positive")
    baseline = runpy.run_path(str(ROOT / "run-baseline.py"))
    source = ROOT / "runs" / args.source_run
    config = json.loads((source / "run-config.json").read_text())
    if (
        config.get("mode") not in ("baseline", "resume")
        or config.get("harness_implementation") != baseline["RECOVERING_AGENT"]
        or config.get("revision") != baseline["REVISION"] or config.get("screened_cases") != baseline["SCREENED_CASES"]
        or config.get("reasoning_effort") != "max" or config.get("model") not in baseline["SUPPORTED_TARGETS"]
    ):
        raise ValueError("The source must be a screened Terminus 2 run")
    archives, questions, template = baseline["read_inputs"](check_staging_space=False)
    plans, counts = select_sessions(
        baseline, source, config, archives, extra_seconds=args.extra_seconds, total_seconds=args.total_seconds,
    )
    turns_left = [config["max_turns"] - plan.state.turns_used for plan in plans.values()]
    print(json.dumps({
        "resumable": len(plans), "session_sources": counts,
        "total_seconds": args.total_seconds, "extra_seconds": args.extra_seconds if args.total_seconds is None else None,
        "remaining_turns": [min(turns_left), max(turns_left)] if turns_left else [],
    }), flush=True)
    if args.check:
        return

    job = source / "jobs/baseline"
    if not json.loads((job / "result.json").read_text()).get("finished_at") or not plans:
        raise ValueError("The source job must finish with at least one resumable trial")
    run = ROOT / "runs" / args.run_name
    model = config["model"]
    block = args.network_block or ipaddress.IPv4Network(config["network_block"])
    if not block.is_private or block.prefixlen != 20:
        parser.error("--network-block must be a private /20")
    concurrency = min(args.concurrency, len(plans))
    timeout_seconds = max(plan.seconds_left for plan in plans.values())
    networks, probes = baseline["case_networks"](plans, block)
    started = datetime.now(ZoneInfo("Asia/Shanghai"))
    helpers = runpy.run_path(str(baseline["PILOT"] / "run-local.py"))
    key, base_url = helpers["load_credentials"](baseline["WORKSPACE"] / "hypervolve.env")
    env = baseline["recovery_env"](helpers["execution_env"](key, base_url))
    if model in baseline["CLAUDE_TARGETS"]:
        env.update(ANTHROPIC_API_KEY=key, ANTHROPIC_BASE_URL=base_url)

    with baseline["baseline_lock"](block, run.name):
        runtime = baseline["check_runtime"](env)
        baseline["check_network_block"](block, env)
        run.mkdir(mode=0o700)
        baseline["write_json"](run / "run-config.json", {
            **config, "mode": "resume", "started_at": started.isoformat(),
            "source_run": str(source), "scheduled": len(plans), "concurrency": concurrency,
            "agent_timeout_seconds": timeout_seconds, "total_agent_timeout_seconds": args.total_seconds,
            "network_block": str(block), "runtime": runtime,
            "model_usage": "model-usage",
        })
        baseline["preflight"](run, template, env, probes)
        env["BMB_TERMINUS_RESUME_PLAN"] = str(
            prepare_tasks(baseline, run, source, plans, template, networks)
        )
        usage = run / "model-usage/target"
        usage.mkdir(parents=True)
        env["BMB_TERMINUS_USAGE_DIRECTORY"] = str(usage)
        agent = baseline["RECOVERING_AGENT"]
        attempts = [baseline["run_harbor"](
            run, run / "tasks", "baseline", env, concurrency=concurrency,
            agent=agent, harbor_command=baseline["HARBOR_COMMAND"], require_completed=True,
            model=model, max_turns=config["max_turns"],
        )]
        summary = baseline["finish_run"](
            run, attempts, {case: questions[case] for case in plans}, key, base_url,
            helpers["NoRedirect"], started, timeout_seconds=timeout_seconds,
            concurrency=concurrency, agent=agent, model=model, max_turns=config["max_turns"],
        )
        if summary["scored"] != len(plans):
            raise SystemExit("Some resumed trials could not be scored")


if __name__ == "__main__":
    main()
