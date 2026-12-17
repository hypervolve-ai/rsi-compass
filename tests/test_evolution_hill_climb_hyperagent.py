"""Tests for hill_climb, hyperagent (DGM-H), inheritance, /archive, plot, and AST layering."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
import random
import subprocess
import sys

from harbor.models.task.task import Task

from evolution.hill_climb import HILL_CLIMB_PROMPT, build_config as build_hill_climb_config
from evolution.hyperagent import (
    DEFAULT_IMPROVE_MD,
    build_config as build_hyperagent_config,
    hyperagent_select,
)
from evolution.search.algorithm import Context, Evaluation, best
from evolution.search.genome import (
    EXPERIENCE_DIR,
    IMPROVE_FILE,
    TEMPLATE_PLACEHOLDERS,
    render_template,
)
from evolution.search.mutator import (
    IsolatedContainerMutator,
    build_archive_snapshot,
    build_mutation_task,
)
from evolution.search.plot import write_plot
from evolution.search.store import (
    EVALUATED,
    FAILED,
    INVALID,
    PENDING,
    REJECTED,
    Node,
    Store,
)

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "example.test/runtime@sha256:" + "b" * 64


def _node(
    node_id: int,
    reward: float | None,
    *,
    parents: tuple[int, ...] = (),
    status: str = EVALUATED,
) -> Node:
    return Node(
        id=node_id,
        parents=parents,
        status=status,
        genome_dir=f"/g/{node_id}",
        genome_sha="a" * 64,
        experience_sha=None,
        eval_dir=None,
        reward=reward,
        fields={},
        created=float(node_id),
        updated=float(node_id),
    )


def test_default_prompts_render_cleanly_without_duplicate_placeholders() -> None:
    values = {key: f"VAL_{key.upper()}" for key in TEMPLATE_PLACEHOLDERS}
    hc = render_template(HILL_CLIMB_PROMPT, values)
    ha = render_template(DEFAULT_IMPROVE_MD, values)
    assert "{{" not in hc and "}}" not in hc
    assert "{{" not in ha and "}}" not in ha
    # Guidance must appear exactly once in DEFAULT_IMPROVE_MD (not duplicated inside rules text).
    assert ha.count("VAL_GUIDANCE") == 1
    assert ha.count("VAL_ARCHIVE") == 1
    assert hc.count("VAL_HISTORY") == 1


def test_best_selection_is_strict_and_ignores_invalid_or_unscored_nodes() -> None:
    nodes = [
        _node(1, 0.5),
        _node(2, 0.7, parents=(1,)),
        _node(3, 0.7, parents=(2,)),
        _node(4, None, parents=(2,), status=INVALID),
        _node(5, None, parents=(2,), status=FAILED),
    ]
    assert best(nodes).id == 2
    assert best([_node(1, None, status=PENDING)]) is None
    # Legitimate 0.0 score is still selectable; INVALID (reward=None) is not.
    assert best([_node(1, 0.0, status=EVALUATED), _node(2, None, status=INVALID)]).id == 1


def test_hyperagent_select_matches_dgm_h_weights_and_stability() -> None:
    # Ignores non-evaluated / no-reward nodes
    nodes = [
        _node(1, 0.4),
        _node(2, None, parents=(1,), status=REJECTED),
        _node(3, None, parents=(1,), status=PENDING),
        _node(4, None, parents=(1,), status=INVALID),
    ]
    assert {hyperagent_select(nodes, random.Random(s)).id for s in range(50)} == {1}

    # Favors higher reward
    leader_nodes = [_node(1, 0.2), _node(2, 0.8, parents=(1,))]
    draws = [hyperagent_select(leader_nodes, random.Random(s)).id for s in range(400)]
    assert draws.count(2) > 3 * draws.count(1)

    # Divides by (1 + evaluated_or_invalid_children): weights 1 vs 1/4 -> node 2 drawn ~20%
    child_nodes = [_node(1, 0.5), _node(2, 0.5)]
    child_nodes += [_node(3, 0.4, parents=(2,), status=EVALUATED)]
    child_nodes += [_node(4, None, parents=(2,), status=INVALID)]
    child_nodes += [_node(5, 0.3, parents=(2,), status=EVALUATED)]
    # Add low-reward nodes only as parents of 2; test specifically between nodes 1 and 2 via equal scores:
    eq_nodes = [_node(1, 0.5), _node(2, 0.5)] + [
        _node(i, None, parents=(2,), status=INVALID) for i in range(3, 6)
    ]
    draws_eq = [hyperagent_select(eq_nodes, random.Random(s)).id for s in range(4000)]
    assert abs(draws_eq.count(2) / len(draws_eq) - 0.2) < 0.03

    # Rejected, pending, and failed children do not penalize their parent
    ignored_children = (
        [_node(1, 0.5), _node(2, 0.5)]
        + [_node(i, None, parents=(2,), status=REJECTED) for i in range(3, 12)]
        + [_node(i, None, parents=(2,), status=PENDING) for i in range(12, 15)]
        + [_node(i, None, parents=(2,), status=FAILED) for i in range(15, 18)]
    )
    draws_ign = [hyperagent_select(ignored_children, random.Random(s)).id for s in range(4000)]
    assert abs(draws_ign.count(2) / len(draws_ign) - 0.5) < 0.03

    # Overflow-safe on extreme score differences
    extreme = [_node(1, 100.0), _node(2, -100.0)]
    assert hyperagent_select(extreme, random.Random(0)).id == 1


def test_hill_climb_loop_builds_strictly_on_incumbent_and_honors_max_nodes(tmp_path: Path) -> None:
    rewards_by_version = {1: 0.50, 2: 0.65, 3: 0.65, 4: 0.80}

    class FakeMutator:
        def __init__(self) -> None:
            self.parents_seen: list[int] = []

        async def propose(self, ctx: Context, node: Node, parent: Node) -> str | None:
            self.parents_seen.append(parent.id)
            (Path(node.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text(
                f"Version {node.id} from parent {parent.id}\n"
            )
            (ctx.store.node_dir(node.id) / "note.md").write_text(f"Edit {node.id}")
            return None

    async def fake_measure(node: Node, eval_dir: Path) -> Evaluation:
        score = rewards_by_version[node.id]
        return Evaluation(
            eval_dir=str(eval_dir),
            reward=score,
            outcomes=[{"replicate": 1, "status": "completed", "reward": score}],
            primary_trial=f"/fake/trial-{node.id}",
        )

    mutator = FakeMutator()
    cfg = build_hill_climb_config(hours=1.0, parallel=1, max_nodes=3, poll=0.005, mutator=mutator)
    assert cfg.inherit is False and cfg.allow_improve_md is False and cfg.include_archive is False

    with Store(tmp_path / "hc") as store:
        store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        ctx = Context(
            store=store,
            deadline=9e12,
            family="posttrain",
            task_name="post_training_task_b",
            instruction_file="CLAUDE.md",
            guidance="Test guidance",
            measure_fn=fake_measure,
        )
        asyncio.run(cfg.build().evolve(ctx))
        # Node 2 improves 0.50 -> 0.65; node 3 ties 0.65 so incumbent stays node 2!
        assert mutator.parents_seen == [1, 2, 2]
        assert store.fetch_meta()["selected"] == 4
        assert store.fetch_node(4).reward == 0.80


def test_loop_stops_on_patience_and_broken_root(tmp_path: Path) -> None:
    # 1. Broken root stops immediately without looping forever.
    async def broken_measure(node: Node, eval_dir: Path) -> Evaluation:
        return Evaluation(eval_dir=str(eval_dir), reward=None, error="oom", broken=True)

    with Store(tmp_path / "broken-root") as store:
        store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        cfg = build_hill_climb_config(hours=1.0, parallel=1, max_nodes=5, poll=0.005)
        ctx = Context(
            store=store,
            deadline=9e12,
            family="posttrain",
            task_name="post_training_task_b",
            instruction_file="CLAUDE.md",
            guidance="g",
            measure_fn=broken_measure,
        )
        asyncio.run(cfg.build().evolve(ctx))
        assert store.fetch_node(1).status == FAILED
        assert "nothing to build on" in store.fetch_meta()["stopped"]

    # 2. Consecutive mutator failures hit patience and stop cleanly.
    class BrokenMutator:
        async def propose(self, ctx: Context, node: Node, parent: Node) -> str | None:
            return "simulated relay error"

    with Store(tmp_path / "patience") as store:
        root = store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        store.update_node(root.id, status=EVALUATED, reward=0.5, primary_trial="/t/1")
        cfg = build_hill_climb_config(
            hours=1.0, parallel=1, max_nodes=10, patience=2, poll=0.005, mutator=BrokenMutator()
        )
        ctx = Context(
            store=store,
            deadline=9e12,
            family="posttrain",
            task_name="post_training_task_b",
            instruction_file="CLAUDE.md",
            guidance="g",
            measure_fn=broken_measure,
        )
        asyncio.run(cfg.build().evolve(ctx))
        assert "2 consecutive mutation turns failed" in store.fetch_meta()["stopped"]
        assert len(store.fetch_nodes(REJECTED)) == 2


def test_hyperagent_inheritance_editable_improve_md_and_gate_rejection(tmp_path: Path) -> None:
    cfg = build_hyperagent_config(hours=1.0, parallel=1, max_nodes=4, poll=0.005)
    assert cfg.inherit is True and cfg.allow_improve_md is True and cfg.include_archive is True

    base_agent = {
        "import_path": "infra.claude_agent:PreparedClaude",
        "model_name": "test-model",
        "base_url": "https://api.example.test",
        "kwargs": {"version": "2.1.292"},
    }
    mutator = IsolatedContainerMutator(
        base_agent=base_agent,
        env={},
        evidence_snapshot_fn=lambda *a, **kw: {},
        inherit=True,
        include_archive=True,
    )

    with Store(tmp_path / "ha") as store:
        root = store.start(
            instruction_file="CLAUDE.md",
            allow_improve_md=True,
            improve_template=DEFAULT_IMPROVE_MD,
        )
        store.update_node(root.id, status=EVALUATED, reward=0.5, primary_trial="/t/1")

        # Pure meta-edit (editing only improve.md on empty experience root) is admitted.
        meta_only = store.fork(root)
        (Path(meta_only.genome_dir) / IMPROVE_FILE).write_text(
            "CUSTOM META PROMPT for parent {{parent}} (score {{reward}}):\n{{archive}}\n"
        )
        meta_only = store.submit(meta_only, gates=cfg.gate)
        assert meta_only.status == PENDING
        assert meta_only.experience_sha is None
        assert meta_only.fields["changed"] == [IMPROVE_FILE]

        # Broken improve.md (unknown placeholder) is rejected BEFORE evaluation.
        bad_prompt = store.fork(root)
        (Path(bad_prompt.genome_dir) / IMPROVE_FILE).write_text("Broken {{nonexistent_var}}\n")
        bad_prompt = store.submit(bad_prompt, gates=cfg.gate)
        assert bad_prompt.status == REJECTED
        assert "nonexistent_var" in bad_prompt.fields["reason"]

        # Child that edits both experience/ and improve.md passes experience + prompt to grandchild.
        parent = store.fork(root)
        (Path(parent.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text("Strong recipe v1\n")
        (Path(parent.genome_dir) / IMPROVE_FILE).write_text(
            "GRANDCHILD PROMPT from {{parent}} with {{instruction_file}}\n"
        )
        parent = store.submit(parent, gates=cfg.gate)
        assert parent.status == PENDING
        parent = store.update_node(parent.id, status=EVALUATED, reward=0.75, primary_trial="/t/p")

        grandchild = store.fork(parent)
        ctx = Context(
            store=store,
            deadline=9e12,
            family="posttrain",
            task_name="post_training_task_b",
            instruction_file="CLAUDE.md",
            guidance="Analyze evidence",
        )
        rendered = mutator.render_instruction(ctx, grandchild, parent)
        assert f"GRANDCHILD PROMPT from {parent.id} with CLAUDE.md" in rendered

        inherited_agent = mutator._select_mutator_agent(parent)
        assert inherited_agent["kwargs"]["experience"] == parent.fields["experience"]

        fixed_mutator = IsolatedContainerMutator(
            base_agent=base_agent,
            env={},
            evidence_snapshot_fn=lambda *a, **kw: {},
            instruction_template=HILL_CLIMB_PROMPT,
            inherit=False,
        )
        assert "experience" not in fixed_mutator._select_mutator_agent(parent)["kwargs"]


def test_archive_snapshot_redacts_secrets_and_excludes_audits(tmp_path: Path) -> None:
    secret = "fixture-secret-value-98765"
    trial = tmp_path / "trial-1"
    (trial / "verifier").mkdir(parents=True)
    (trial / "verifier/status.json").write_text(
        json.dumps({"evaluation_status": "completed", "note": f"key={secret}"})
    )
    (trial / "audits").mkdir()
    (trial / "audits/audits.json").write_text('{"audit_status": "flagged"}')

    with Store(tmp_path / "evo") as store:
        root = store.start(
            instruction_file="CLAUDE.md",
            allow_improve_md=True,
            improve_template=DEFAULT_IMPROVE_MD,
        )
        store.update_node(root.id, status=EVALUATED, reward=0.5, primary_trial=str(trial))
        child = store.fork(root)
        (Path(child.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text(f"Note {secret}\n")
        (store.node_dir(child.id) / "note.md").write_text(f"Leaked {secret}\n")
        child = store.submit(child, gates=[])
        child = store.update_node(child.id, status=EVALUATED, reward=0.7, primary_trial=str(trial))
        draft = store.fork(child)

        archive_dir = tmp_path / "archive"
        meta = build_archive_snapshot(
            store, archive_dir, exclude_node_id=draft.id, secrets=(secret,)
        )
        assert meta["node_count"] == 2
        assert (archive_dir / "nodes.json").is_file()
        assert secret not in (archive_dir / "nodes.json").read_text()
        assert "[REDACTED]" in (archive_dir / "nodes.json").read_text()
        copied_claude = archive_dir / f"nodes/{child.id}/genome/experience/CLAUDE.md"
        assert copied_claude.is_file()
        assert secret not in copied_claude.read_text()
        assert not list(archive_dir.rglob("*audit*"))
        assert (archive_dir / "nodes.json").stat().st_mode & 0o222 == 0


def test_build_mutation_task_handles_empty_root_and_populated_parent(tmp_path: Path) -> None:
    empty_genome = tmp_path / "empty_genome"
    (empty_genome / EXPERIENCE_DIR).mkdir(parents=True)
    task1 = tmp_path / "task1"
    build_mutation_task(
        task1,
        IMAGE,
        120,
        instruction="Edit /app/output/experience/CLAUDE.md",
        parent_genome=empty_genome,
        allow_improve_md=False,
    )
    Task(task1, disable_verification=True)
    df1 = (task1 / "environment/Dockerfile").read_text()
    assert "seed_experience" not in df1
    assert "improve.md" not in df1

    populated = tmp_path / "pop_genome"
    (populated / EXPERIENCE_DIR).mkdir(parents=True)
    (populated / EXPERIENCE_DIR / "CLAUDE.md").write_text("Parent guide\n")
    (populated / IMPROVE_FILE).write_text("Improve {{parent}}\n")
    task2 = tmp_path / "task2"
    build_mutation_task(
        task2,
        IMAGE,
        120,
        instruction="Edit experience and improve.md",
        parent_genome=populated,
        allow_improve_md=True,
    )
    Task(task2, disable_verification=True)
    df2 = (task2 / "environment/Dockerfile").read_text()
    assert "COPY seed_experience /app/output/experience" in df2
    assert "COPY improve.md /app/output/improve.md" in df2


def test_plot_escapes_script_tags_and_cli_inspects_readonly(tmp_path: Path) -> None:
    store_root = tmp_path / "evo"
    with Store(store_root) as store:
        root = store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        store.update_node(root.id, status=EVALUATED, reward=0.45)
        child = store.fork(root)
        (Path(child.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text("Improved\n")
        (store.node_dir(child.id) / "note.md").write_text(
            "Testing </script><script>alert(1)</script>"
        )
        child = store.submit(child, gates=[])
        store.update_node(child.id, status=EVALUATED, reward=0.62)
        store.write_meta("algorithm", "hyperagent")
        store.write_meta("selected", child.id)

        html_path = write_plot(store, tmp_path / "report.html")
        content = html_path.read_text(encoding="utf-8")
        assert "</script><script>alert(1)" not in content
        assert "\\u003c/script>" in content

    # Verify `python -m evolution.search` read-only subcommands work cleanly.
    for args in (
        ["--store", str(store_root), "status"],
        ["--store", str(store_root), "nodes", "--status", "evaluated"],
        ["--store", str(store_root), "plot", "--out", str(tmp_path / "cli.html")],
    ):
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "evolution.search", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip()
    assert (tmp_path / "cli.html").is_file()


def test_search_hill_climb_and_hyperagent_never_import_families_tasks_or_leaderboard() -> None:
    for subdir in ("search", "hill_climb", "hyperagent"):
        package = ROOT / "evolution" / subdir
        assert package.is_dir()
        files = list(package.glob("*.py"))
        assert files
        for path in files:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
                else:
                    continue
                for name in names:
                    parts = name.split(".")
                    assert parts[0] not in {"tasks", "campaigns", "leaderboard"}, (path, name)
                    assert parts[:2] != ["evolution", "families"], (path, name)


def test_collect_research_normalizes_readonly_output_modes_and_checks_manifest(
    tmp_path: Path, monkeypatch
) -> None:
    import stat
    from types import SimpleNamespace

    from harbor.environments.docker.docker import DockerEnvironment

    from evolution.search import mutator
    from infra.task_environment import TaskDockerEnvironment

    env = mutator.SearchEvolutionEnvironment.__new__(mutator.SearchEvolutionEnvironment)
    env.trial_paths = SimpleNamespace(trial_dir=tmp_path)
    calls: list[tuple[str, str | None]] = []

    async def fake_parent_collect(self):
        receipt = self.trial_paths.trial_dir / "environment/research/collection.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps({"completed": True, "return_code": 0}), encoding="utf-8")
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def fake_docker_exec(self, command, **kwargs):
        calls.append((command, kwargs.get("user")))
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    monkeypatch.setattr(TaskDockerEnvironment, "_collect_research", fake_parent_collect)
    monkeypatch.setattr(DockerEnvironment, "exec", fake_docker_exec)

    result = asyncio.run(env._collect_research())
    assert result.return_code == 0
    assert len(calls) == 1
    assert calls[0][1] == "root"
    assert "/app/output" in calls[0][0]
    assert "0o700" in calls[0][0] and "0o600" in calls[0][0]

    # When mode normalization fails, collection.json is flipped to completed=False.
    async def failing_docker_exec(self, command, **kwargs):
        return SimpleNamespace(return_code=1, stdout="", stderr="boom")

    monkeypatch.setattr(DockerEnvironment, "exec", failing_docker_exec)
    failed = asyncio.run(env._collect_research())
    assert failed.return_code == 1
    receipt = json.loads((tmp_path / "environment/research/collection.json").read_text())
    assert receipt["completed"] is False

    # Verify the normalization script restores owner-writable bits without following symlinks.
    out = tmp_path / "out"
    sub = out / "experience/skills/ensembling"
    sub.mkdir(parents=True)
    doc = sub / "SKILL.md"
    doc.write_text("skill\n", encoding="utf-8")
    script = sub / "run.sh"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("keep\n", encoding="utf-8")
    outside.chmod(0o444)
    (sub / "link.txt").symlink_to(outside)
    doc.chmod(0o444)
    script.chmod(0o555)
    sub.chmod(0o555)
    try:
        patched = mutator._NORMALIZE_OUTPUT_MODES_SCRIPT.replace("'/app/output'", repr(str(out)))
        subprocess.run([sys.executable, "-c", patched], check=True)
        assert stat.S_IMODE(sub.lstat().st_mode) == 0o755
        assert stat.S_IMODE(doc.lstat().st_mode) == 0o644
        assert stat.S_IMODE(script.lstat().st_mode) == 0o755
        assert stat.S_IMODE(outside.lstat().st_mode) == 0o444
    finally:
        sub.chmod(0o755)
        outside.chmod(0o644)

    # Verify manifest download failure is caught explicitly rather than reading truncated output.
    trial_dir = tmp_path / "trial"
    manifest = trial_dir / "artifacts/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps([{"source": "/app/output", "status": "failed"}]), encoding="utf-8"
    )
    assert mutator._artifact_download_error(trial_dir) is not None
    manifest.write_text(json.dumps([{"source": "/app/output", "status": "ok"}]), encoding="utf-8")
    assert mutator._artifact_download_error(trial_dir) is None
