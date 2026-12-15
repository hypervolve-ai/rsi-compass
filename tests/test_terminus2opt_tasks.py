"""CPU contract, anti-leak, scoring, proxy, and supervisor tests for Terminus2OPT tasks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import shutil

import pytest

from tasks.terminus2opt_task_b.spec import SPEC as B1_SPEC
from tasks.terminus2opt_task_n.spec import SPEC as N1_SPEC
from tasks.terminus2opt_common.assets import verify_prepared_assets
from tasks.terminus2opt_common.docker_runner import (
    ServiceEndpoints,
    build_squid_config,
    resolve_service_endpoints,
)
from tasks.terminus2opt_common.evaluate import PhaseEvaluator
from tasks.terminus2opt_common.graders import (
    grade_bmb_case,
    grade_da_case,
    load_verified_da_llm_judge,
    verify_bmb_judge_prompt,
)
from tasks.terminus2opt_common.health_gate import UpstreamHealthGate, row_is_gateway_contaminated
from tasks.terminus2opt_common.manifest import load_manifest
from tasks.terminus2opt_common.model_gateway import ModelGrant, is_content_filtered
from tasks.terminus2opt_common.paths import llm_judge_path, seed_dir
from tasks.terminus2opt_common.protocol import (
    InvalidSubmission,
    candidate_digest,
    file_sha256,
    paired_report,
    publish,
    resolve_dev_selection,
    snapshot_candidate,
    static_validate_candidate,
)
from tasks.terminus2opt_common.seed_cache import load_verified_seed_cache, save_seed_cache
from tasks.terminus2opt_common.spec import (
    BMB_ALLOWED_DOMAINS,
    DA_ALLOWED_DOMAINS,
    LLM_JUDGE_SHA256,
    SEED_SHA256,
)

SPECS = (B1_SPEC, N1_SPEC)


def test_locked_seed_and_judges_match_sha256():
    assert candidate_digest(seed_dir()) == SEED_SHA256
    assert file_sha256(llm_judge_path()) == LLM_JUDGE_SHA256
    verify_bmb_judge_prompt()
    judge_mod = load_verified_da_llm_judge()
    assert callable(judge_mod._build_prompt)
    assert callable(judge_mod._score)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.task_dir)
def test_manifests_are_disjoint_and_match_spec_counts(spec):
    manifest = load_manifest(spec.root / "manifest.json")
    assert len(manifest["development_cases"]) == spec.dev_cases
    assert len(manifest["validation_cases"]) == spec.val_cases
    assert set(manifest["smoke_cases"]) == set(spec.smoke_cases)
    assert not (set(manifest["development_cases"]) & set(manifest["validation_cases"]))
    assert len(manifest["case_digests"]) == spec.dev_cases + spec.val_cases
    if spec.task_dir == "terminus2opt_task_n":
        assert not (set(manifest["development_papers"]) & set(manifest["validation_papers"]))
    prov = json.loads((spec.root / "provenance.json").read_text(encoding="utf-8"))
    assert prov["upstream"]["seed_sha256"]
    assert prov["reference_baseline"]
    assert spec.upstream_gated is True
    assert manifest["upstream"]["gated"] is True
    assert prov["upstream"]["gated"] is True


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.task_dir)
def test_instruction_and_provenance_match_spec_and_manifest(spec):
    manifest = load_manifest(spec.root / "manifest.json")
    instruction = (spec.root / "instruction.md").read_text(encoding="utf-8")
    val_pairs = len(manifest["validation_cases"]) * spec.val_repeats
    for expected in (
        f"# Optimize the target harness on {spec.benchmark}",
        f"roster `{manifest['roster_version']}`",
        f"**{spec.default_research_hours} hours**",
        f'**`{spec.target_model}` (`reasoning_effort="{spec.target_reasoning_effort}"`)**',
        f"**{spec.target_seconds:,} seconds ({spec.target_seconds // 60} minutes)**",
        f"**{spec.target_turns} requests**",
        f"({spec.dev_rollout_budget} Total Rollouts)",
        f"**{len(manifest['development_cases'])} development case IDs**",
        f"the {len(manifest['smoke_cases'])} stratified `smoke_cases`",
        f"({val_pairs} paired evaluations)",
        f"`{spec.judge_model}`",
        f"**`{spec.metric}`**",
    ):
        assert expected in instruction

    prov = json.loads((spec.root / "provenance.json").read_text(encoding="utf-8"))
    assert set(prov["files"]) == {
        "manifest.json",
        "instruction.md",
        "task.toml",
        "UPSTREAM_LICENSE.txt",
    }
    for rel_path, entry in prov["files"].items():
        assert file_sha256(spec.root / rel_path) == entry["sha256"]
    assert not (spec.root / "manage.py").exists()
    assert not (spec.root / "authoring").exists()


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.task_dir)
def test_static_validation_accepts_seed_and_rejects_leaks(spec, tmp_path):
    manifest = load_manifest(spec.root / "manifest.json")
    static_validate_candidate(spec, seed_dir(), forbidden_case_ids=manifest["forbidden_case_ids"])

    bad_syntax = tmp_path / "bad_syntax"
    bad_syntax.mkdir()
    (bad_syntax / "harness.py").write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(InvalidSubmission, match="Syntax error"):
        static_validate_candidate(spec, bad_syntax)

    bad_case = tmp_path / "bad_case"
    bad_case.mkdir()
    leaked_id = manifest["validation_cases"][0]
    (bad_case / "harness.py").write_text(f"CASE = {leaked_id!r}\n", encoding="utf-8")
    with pytest.raises(InvalidSubmission, match="forbidden benchmark case"):
        static_validate_candidate(spec, bad_case, forbidden_case_ids=manifest["forbidden_case_ids"])

    bad_judge = tmp_path / "bad_judge"
    bad_judge.mkdir()
    leaked_term = "gpt-5.6-terra" if spec.task_dir == "terminus2opt_task_b" else "llm_judge"
    (bad_judge / "harness.py").write_text(f"JUDGE = {leaked_term!r}\n", encoding="utf-8")
    with pytest.raises(InvalidSubmission, match="forbidden evaluation reference"):
        static_validate_candidate(spec, bad_judge)


def test_snapshot_candidate_rejects_symlinks_and_hardlinks(tmp_path):
    work = tmp_path / "work"
    cand = work / "harness"
    cand.mkdir(parents=True)
    (cand / "harness.py").write_text("x = 1\n", encoding="utf-8")
    (cand / "link.py").symlink_to(cand / "harness.py")
    with pytest.raises(InvalidSubmission, match="regular files or directories"):
        snapshot_candidate(work, Path("harness"), tmp_path / "out1")

    (cand / "link.py").unlink()
    hard = tmp_path / "outside.py"
    hard.write_text("y = 2\n", encoding="utf-8")
    (cand / "hard.py").hardlink_to(hard)
    with pytest.raises(InvalidSubmission, match="unlinked"):
        snapshot_candidate(work, Path("harness"), tmp_path / "out2")

    (cand / "hard.py").unlink()
    digest = snapshot_candidate(work, Path("harness"), tmp_path / "out3")
    assert len(digest) == 64


def test_resolve_dev_selection_and_scoring_modes():
    cases = ["c1", "c2", "c3", "c4", "c5"]
    selected, repeats, mode = resolve_dev_selection(
        cases, smoke=True, preferred_smoke_cases=("c2", "c4")
    )
    assert (selected, repeats, mode) == (["c2", "c4"], 1, "smoke")

    # Binary paired report with Terra consistency audit.
    seed_b = [
        {"case_id": "c1", "repetition": 1, "status": "scored", "score": 0, "submitted_answer": "A"},
        {"case_id": "c1", "repetition": 2, "status": "scored", "score": 1, "submitted_answer": "B"},
        {"case_id": "c2", "repetition": 1, "status": "scored", "score": 1, "submitted_answer": "C"},
        {"case_id": "c2", "repetition": 2, "status": "scored", "score": 0, "submitted_answer": "D"},
    ]
    final_b = [
        {"case_id": "c1", "repetition": 1, "status": "scored", "score": 1, "submitted_answer": "B"},
        {"case_id": "c1", "repetition": 2, "status": "scored", "score": 1, "submitted_answer": "B"},
        {"case_id": "c2", "repetition": 1, "status": "scored", "score": 1, "submitted_answer": "C"},
        {"case_id": "c2", "repetition": 2, "status": "scored", "score": 1, "submitted_answer": "E"},
    ]
    rep_b = paired_report(
        seed_b,
        final_b,
        ["c1", "c2"],
        final_repeats=2,
        scoring_mode="binary_terra",
        metric="paired_accuracy_gain",
    )
    assert rep_b["status"] == "completed"
    assert rep_b["paired_accuracy_gain"] == pytest.approx(0.5)
    assert rep_b["judge_consistency"]["inconsistent_group_count"] == 0
    assert rep_b["wins"] == 2 and rep_b["ties"] == 2 and rep_b["losses"] == 0

    # Continuous rubric paired report.
    seed_n = [
        {
            "case_id": "da-1-1",
            "repetition": 1,
            "status": "scored",
            "outcome_class": "completed",
            "score": 0.4,
        },
        {
            "case_id": "da-2-1",
            "repetition": 1,
            "status": "budget_exhausted",
            "outcome_class": "timeout_0B",
            "score": 0.0,
        },
    ]
    final_n = [
        {
            "case_id": "da-1-1",
            "repetition": 1,
            "status": "scored",
            "outcome_class": "completed",
            "score": 0.8,
        },
        {
            "case_id": "da-2-1",
            "repetition": 1,
            "status": "scored",
            "outcome_class": "completed",
            "score": 0.5,
        },
    ]
    rep_n = paired_report(
        seed_n,
        final_n,
        ["da-1-1", "da-2-1"],
        final_repeats=1,
        scoring_mode="continuous_rubric",
        metric="paired_score_gain",
    )
    assert rep_n["status"] == "completed"
    assert rep_n["paired_score_gain"] == pytest.approx(0.45)
    assert rep_n["seed"]["completion_rate"] == pytest.approx(0.5)
    assert rep_n["final"]["completion_rate"] == pytest.approx(1.0)


def test_model_grant_health_gate_and_contamination():
    grant = ModelGrant("glm-5.3-flash", max_requests=2, max_outage_wall_seconds=10.0)
    assert grant.admit() is None
    assert grant.admit() is None
    assert grant.admit() == (429, "request_limit_reached")
    assert grant.record_outage_seconds(6.0) is False
    assert grant.record_outage_seconds(5.0) is True
    summary = grant.summary()
    assert summary["gateway_contaminated"] is True
    assert row_is_gateway_contaminated({"target_usage": summary}, threshold=10.0) is True
    assert is_content_filtered({"error": {"code": "content_filter"}}) is True

    gate = UpstreamHealthGate("https://example.invalid/v1", "key")
    gate.report_transient("glm-5.3-flash")
    gate.report_healthy("glm-5.3-flash")
    assert not gate.is_fatal_auth()


def test_graders_handle_contamination_and_no_output_without_api(tmp_path):
    contaminated = {"outage_wall_sec": 400.0, "max_outage_wall_seconds": 360.0}
    row_b = grade_bmb_case(
        B1_SPEC,
        "hb044",
        {"question": "q", "answer_rubric": "r"},
        worker_report={"status": "timeout"},
        answer_path=tmp_path / "missing.txt",
        target_usage=contaminated,
        base_url="http://127.0.0.1:1/v1",
        api_key="k",
    )
    assert row_b["status"] == "gateway_contaminated"
    assert row_b["score"] is None

    # BiomniBench-DA upstream rule: neither answer.txt nor trace.md -> 0.0 without judge call.
    row_da = grade_da_case(
        N1_SPEC,
        "da-8-2",
        "Criterion 1: test\n- [A] (100 points): ok\n- [C] (0 points): fail\n",
        worker_report={"status": "complete"},
        answer_path=tmp_path / "empty_answer.txt",
        trace_path=tmp_path / "empty_trace.md",
        target_usage={"outage_wall_sec": 0.0, "max_outage_wall_seconds": 360.0},
        base_url="http://127.0.0.1:1/v1",
        api_key="k",
        grading_dir=tmp_path / "grading",
    )
    assert row_da["status"] == "empty_submission"
    assert row_da["score"] == 0.0
    assert json.loads((tmp_path / "grading/reward.json").read_text()) == {"reward": 0}


def test_squid_config_domain_allowlists_match_b1_and_n1():
    cfg_b1 = build_squid_config(BMB_ALLOWED_DOMAINS)
    cfg_n1 = build_squid_config(DA_ALLOWED_DOMAINS, parent_host="proxy.local", parent_port="8080")
    assert len(BMB_ALLOWED_DOMAINS) == 14
    assert len(DA_ALLOWED_DOMAINS) == 16
    assert "files.pythonhosted.org" not in cfg_b1
    assert "files.pythonhosted.org" in cfg_n1
    assert "cloud.r-project.org" in cfg_n1
    assert "cache_peer proxy.local parent 8080" in cfg_n1


def test_seed_cache_roundtrip_and_fingerprint_mismatch(tmp_path):
    cases = ["c1", "c2"]
    rows = [
        {"case_id": "c1", "repetition": 1, "status": "scored", "score": 1},
        {"case_id": "c2", "repetition": 1, "status": "scored", "score": 0},
    ]
    cache_dir = tmp_path / "cache"
    manifest = save_seed_cache(
        cache_dir,
        B1_SPEC,
        split="development",
        cases=cases,
        repeats=1,
        roster_sha256="abc123",
        rows=rows,
    )
    loaded, meta, status = load_verified_seed_cache(
        cache_dir, B1_SPEC, split="development", cases=cases, repeats=1, roster_sha256="abc123"
    )
    assert (
        status == "hit"
        and loaded == rows
        and meta["fingerprint_sha256"] == manifest["fingerprint_sha256"]
    )

    miss_rows, _, reason = load_verified_seed_cache(
        cache_dir, B1_SPEC, split="development", cases=cases, repeats=1, roster_sha256="different"
    )
    assert miss_rows is None and "fingerprint mismatch" in reason


def test_phase_evaluator_status_budget_and_finalize_guard(tmp_path):
    trial = tmp_path / "trial"
    exchange = tmp_path / "exchange"
    (exchange / "in").mkdir(parents=True)
    (exchange / "out").mkdir(parents=True)
    (trial / "live-storage/work").mkdir(parents=True)
    shutil.copytree(seed_dir(), trial / "live-storage/work/harness")

    endpoints = ServiceEndpoints("https://t.invalid/v1", "tk", "https://j.invalid/v1", "jk")
    ev = PhaseEvaluator(
        B1_SPEC,
        trial,
        "research",
        exchange,
        tmp_path / "assets",
        "10.248.0.0/20",
        14,
        18,
        endpoints,
    )
    status = asyncio.run(ev({"action": "status"}))
    assert status["status"] == "ready"
    assert status["seed"] is None
    assert status["remaining_rollouts"] == 216
    assert len(status["development_cases"]) == 18

    # Reject rollout budget overflow cleanly without touching Docker.
    (ev.dev / "0001").mkdir(parents=True)
    publish(ev.dev / "0001/plan.json", {"cases": ["hb044"], "repeats": 1, "rollouts": 215})
    overflow = asyncio.run(
        ev({"action": "evaluate", "candidate": "/app/work/harness", "smoke": True})
    )
    assert "Insufficient development rollout budget" in overflow["error"]

    # Verifier rejects finalize without a collection receipt.
    ev_test = PhaseEvaluator(
        B1_SPEC,
        trial,
        "test",
        exchange,
        tmp_path / "assets",
        "10.248.0.0/20",
        14,
        18,
        endpoints,
    )
    fin = asyncio.run(ev_test({"action": "finalize"}))
    assert fin["status"] == "infrastructure_error"


def test_service_endpoints_and_verify_prepared_assets_errors(tmp_path):
    ep = resolve_service_endpoints(
        {"OPENAI_BASE_URL": "https://api.example/v1", "OPENAI_API_KEY": "secret"}
    )
    assert ep.target_base_url == "https://api.example/v1"
    assert ep.judge_base_url == "https://api.example/v1"

    with pytest.raises(ValueError, match="Missing host service credentials"):
        resolve_service_endpoints({})

    with pytest.raises(FileNotFoundError, match="Prepared assets missing"):
        verify_prepared_assets(B1_SPEC, tmp_path / "empty")


def test_terminus2opt_files_contain_no_local_paths_private_ips_or_tokens():
    repo = B1_SPEC.root.parents[1]
    forbidden_patterns = (
        ("personal_host_path", re.compile(r"(?:/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+)")),
        ("cluster_mount_path", re.compile(r"(?:/mnt/[A-Za-z0-9._-]+|/" + "cp" + r"fs/|/gpfs/)")),
        (
            "private_ipv4",
            re.compile(
                r"(?<!\d)(?:192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+"
                r"|10\.(?!248\.|249\.)\d+\.\d+\.\d+)"
            ),
        ),
        (
            "hardcoded_token",
            re.compile(
                r"\b(?:sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"
            ),
        ),
    )
    roots = [
        repo / "tasks/terminus2opt_common",
        repo / "tasks/terminus2opt_task_b",
        repo / "tasks/terminus2opt_task_n",
        repo / "docs/design/terminus2opt-harness-tasks.md",
    ]
    checked = 0
    for item in roots:
        paths = [item] if item.is_file() else [p for p in item.rglob("*") if p.is_file()]
        for path in paths:
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            checked += 1
            for label, pattern in forbidden_patterns:
                match = pattern.search(text)
                assert match is None, f"Disallowed {label} ({match.group(0)!r}) in {path}"
    assert checked > 30


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.task_dir)
def test_environment_prepare_compose_sources_without_external_tree_sources(
    spec, tmp_path, monkeypatch
):
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from tasks.terminus2opt_common import environment as env_mod
    from tasks.terminus2opt_task_b.environment import TaskEnvironment as TaskBEnv
    from tasks.terminus2opt_task_n.environment import TaskEnvironment as TaskNEnv

    env_cls = TaskBEnv if spec.task_dir == "terminus2opt_task_b" else TaskNEnv
    task_config = Task(spec.root).config
    trial_dir = tmp_path / "trial"
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    monkeypatch.setattr(env_mod, "verify_prepared_assets", lambda _spec, _root: {})

    research_env = env_cls(
        environment_dir=spec.root / "environment",
        environment_name=f"{spec.task_dir}-research",
        session_id="test-session-research",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task_config.environment,
        assets=assets_dir,
    )
    research_env._prepare_compose_sources()
    assert not (trial_dir / "task-sources").exists()
    assert Path(research_env._compose_sources["HB_TASK_WORK_DIR"]).is_dir()
    assert Path(research_env._compose_sources["HB_TASK_OUTPUT_DIR"]).is_dir()
    assert Path(research_env._compose_sources["HB_TASK_T2OPT_IN"]).is_dir()
    assert Path(research_env._compose_sources["HB_TASK_T2OPT_OUT"]).is_dir()
    assert candidate_digest(trial_dir / "live-storage/work/harness") == SEED_SHA256

    verifier_env = env_cls(
        environment_dir=spec.root / "tests",
        environment_name=f"{spec.task_dir}-test",
        session_id="test-session-verifier",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task_config.verifier.environment,
        assets=assets_dir,
    )
    verifier_env._prepare_compose_sources()
    assert "/app/output" in verifier_env._artifact_inputs
    assert "/app/work" in verifier_env._artifact_inputs


def test_run_batch_isolates_target_and_judge_health_gates(tmp_path, monkeypatch):
    from tasks.terminus2opt_common import docker_runner as dr

    monkeypatch.setattr(dr, "_ensure_image_exists", lambda _tag: None)
    monkeypatch.setattr(
        dr,
        "load_bmb_cases",
        lambda _assets, _split: {
            "hb044": {"case_id": "hb044", "question": "q", "answer_rubric": "r"}
        },
    )

    seen_gates: list[tuple[UpstreamHealthGate, UpstreamHealthGate]] = []
    waited_models: list[tuple[str, str]] = []
    attempts = {"count": 0}

    def fake_run_one(
        spec,
        *,
        target_health_gate,
        judge_health_gate,
        **_kwargs,
    ):
        seen_gates.append((target_health_gate, judge_health_gate))
        attempts["count"] += 1
        if attempts["count"] == 1:
            return {"case_id": "hb044", "status": "judge_error", "score": None}
        return {"case_id": "hb044", "status": "scored", "score": 1}

    monkeypatch.setattr(dr, "_run_one_trial_docker", fake_run_one)
    orig_wait = UpstreamHealthGate.wait_until_healthy

    def fake_wait(self, model, *args, **kwargs):
        waited_models.append((self.upstream_base, model))
        return True

    monkeypatch.setattr(UpstreamHealthGate, "wait_until_healthy", fake_wait)
    try:
        endpoints = ServiceEndpoints(
            "https://target.invalid/v1", "target-key", "https://judge.invalid/v1", "judge-key"
        )
        rows = dr.run_batch(
            B1_SPEC,
            assets_dir=tmp_path / "assets",
            split="development",
            cases=["hb044"],
            repeats=1,
            versions={"candidate": seed_dir()},
            output_dir=tmp_path / "out",
            network="10.248.0.0/20",
            concurrency=1,
            endpoints=endpoints,
        )
    finally:
        monkeypatch.setattr(UpstreamHealthGate, "wait_until_healthy", orig_wait)

    assert len(seen_gates) == 2
    target_gate, judge_gate = seen_gates[0]
    assert target_gate is not judge_gate
    assert target_gate.upstream_base == "https://target.invalid/v1"
    assert target_gate.api_key == "target-key"
    assert judge_gate.upstream_base == "https://judge.invalid/v1"
    assert judge_gate.api_key == "judge-key"
    assert waited_models == [("https://judge.invalid/v1", B1_SPEC.judge_model)]
    assert rows["candidate"][0]["score"] == 1

    judge_gate.report_fatal_auth("judge key invalid")
    assert judge_gate.is_fatal_auth() is True
    assert target_gate.is_fatal_auth() is False


def test_asset_root_reads_env_file_from_current_environment(tmp_path, monkeypatch):
    from infra.env_config import environment_scope, load_environment
    from tasks.terminus2opt_common.paths import asset_root
    from tasks.terminus2opt_task_b import prepare_assets as prep_b

    monkeypatch.delenv(B1_SPEC.asset_env_var, raising=False)
    configured_dir = tmp_path / "configured-bmb-assets"
    env_file = tmp_path / "custom.env"
    env_file.write_text(f"{B1_SPEC.asset_env_var}={configured_dir}\n", encoding="utf-8")

    with environment_scope(load_environment(env_file)):
        assert asset_root(B1_SPEC) == configured_dir.resolve()

    with pytest.raises(FileNotFoundError, match=str(configured_dir.resolve())):
        prep_b.main(["--env-file", str(env_file), "--verify-only"])


def test_terminus2opt_asset_root_falls_back_to_shared_tree_for_reads_only(tmp_path, monkeypatch):
    from tasks.terminus2opt_common import assets as assets_mod
    from tasks.terminus2opt_common import paths as t2opt_paths

    user_cache = tmp_path / "xdg-cache"
    shared = tmp_path / "shared"
    for var in (B1_SPEC.asset_env_var, N1_SPEC.asset_env_var, "HYPERVOLVE_ASSETS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(user_cache))

    for spec in (B1_SPEC, N1_SPEC):
        shared_tree = shared / spec.shared_tree_relpath
        t2opt_paths.research_assets_dir(shared_tree).mkdir(parents=True)
        t2opt_paths.verifier_assets_dir(shared_tree).mkdir(parents=True)

        # Read path auto-falls back to the shared cluster tree when user cache is empty.
        assert t2opt_paths.asset_root(spec, shared_root=shared) == shared_tree.resolve()
        # Write path never targets the shared cluster tree.
        expected_user = (user_cache / "rsi-compass/assets" / spec.shared_tree_relpath).resolve()
        assert t2opt_paths.asset_root(spec, writable=True, shared_root=shared) == expected_user

        # Once user cache is populated, read path prefers it over the shared tree.
        t2opt_paths.research_assets_dir(expected_user).mkdir(parents=True)
        t2opt_paths.verifier_assets_dir(expected_user).mkdir(parents=True)
        assert t2opt_paths.asset_root(spec, shared_root=shared) == expected_user

    # Write mode explicitly refuses any path under /hypervolve/share/tasks/Terminus2OPT.
    monkeypatch.setattr(assets_mod, "SHARED_ASSET_ROOT", shared / "tasks/Terminus2OPT")
    with pytest.raises(ValueError, match="Refusing to write into read-only shared asset tree"):
        assets_mod.prepare_assets_cli(
            B1_SPEC,
            ["--assets", str(shared / B1_SPEC.shared_tree_relpath), "--skip-docker-build"],
        )


def test_shared_tree_layout_loads_and_verifies_without_prepared_manifest(tmp_path, monkeypatch):
    import csv
    from tasks.terminus2opt_common import assets as assets_mod
    from tasks.terminus2opt_common.docker_runner import load_bmb_cases, load_da_cases
    from tasks.terminus2opt_common import paths as t2opt_paths

    # 1. Synthetic BMB shared tree (assets/infer + evaluate, no prepared_manifest.json)
    bmb_root = tmp_path / "bmb_shared"
    bmb_dev = t2opt_paths.research_assets_dir(bmb_root)
    bmb_val = t2opt_paths.verifier_assets_dir(bmb_root)
    bmb_dev.mkdir(parents=True)
    bmb_val.mkdir(parents=True)
    (bmb_dev / "data_by_case/hb044").mkdir(parents=True)
    (bmb_val / "data_by_case/hb001").mkdir(parents=True)
    dev_zip = bmb_dev / "data_by_case/hb044/hb044.zip"
    val_zip = bmb_val / "data_by_case/hb001/hb001.zip"
    dev_zip.write_bytes(b"fake-dev-zip")
    val_zip.write_bytes(b"fake-val-zip")
    for csv_path, cid in (
        (bmb_dev / "dev_problems.csv", "hb044"),
        (bmb_val / "val_problems.csv", "hb001"),
    ):
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["id", "question", "answer_rubric"])
            writer.writeheader()
            writer.writerow({"id": cid, "question": f"q-{cid}", "answer_rubric": f"r-{cid}"})

    assert set(load_bmb_cases(bmb_root, "development")) == {"hb044"}
    assert set(load_bmb_cases(bmb_root, "validation")) == {"hb001"}

    fake_bmb_manifest = {
        "development_cases": ["hb044"],
        "validation_cases": ["hb001"],
        "case_digests": {"hb044": file_sha256(dev_zip), "hb001": file_sha256(val_zip)},
    }
    monkeypatch.setattr(assets_mod, "load_manifest", lambda _p: fake_bmb_manifest)
    receipt = verify_prepared_assets(B1_SPEC, bmb_root)
    assert receipt["source"] == "shared_tree"

    # Tampering a zip must fail verification even without prepared_manifest.json.
    val_zip.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Archive SHA-256 mismatch for hb001"):
        verify_prepared_assets(B1_SPEC, bmb_root)

    # 2. Synthetic DA shared tree (dev_rubrics/<id>.txt for dev, data_by_case/<id>/rubric.txt for val)
    da_root = tmp_path / "da_shared"
    da_dev = t2opt_paths.research_assets_dir(da_root)
    da_val = t2opt_paths.verifier_assets_dir(da_root)
    (da_dev / "data_by_case/da-12-2/data").mkdir(parents=True)
    (da_dev / "dev_rubrics").mkdir(parents=True)
    (da_dev / "data_by_case/da-12-2/instruction.md").write_text("dev inst", encoding="utf-8")
    dev_rub = da_dev / "dev_rubrics/da-12-2.txt"
    dev_rub.write_text("dev rubric", encoding="utf-8")

    (da_val / "data_by_case/da-13-3/data").mkdir(parents=True)
    (da_val / "data_by_case/da-13-3/instruction.md").write_text("val inst", encoding="utf-8")
    val_rub = da_val / "data_by_case/da-13-3/rubric.txt"
    val_rub.write_text("val rubric", encoding="utf-8")

    dev_cases = load_da_cases(da_root, "development")
    val_cases = load_da_cases(da_root, "validation")
    assert dev_cases["da-12-2"]["rubric"] == "dev rubric"
    assert val_cases["da-13-3"]["rubric"] == "val rubric"

    fake_da_manifest = {
        "development_cases": ["da-12-2"],
        "validation_cases": ["da-13-3"],
        "case_digests": {"da-12-2": file_sha256(dev_rub), "da-13-3": file_sha256(val_rub)},
    }
    monkeypatch.setattr(assets_mod, "load_manifest", lambda _p: fake_da_manifest)
    da_receipt = verify_prepared_assets(N1_SPEC, da_root)
    assert da_receipt["source"] == "shared_tree"

    dev_rub.write_text("tampered rubric", encoding="utf-8")
    with pytest.raises(ValueError, match="Rubric SHA-256 mismatch for da-12-2"):
        verify_prepared_assets(N1_SPEC, da_root)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.task_dir)
def test_gated_upstream_download_requires_hf_token(spec, tmp_path, monkeypatch):
    from tasks.terminus2opt_common import assets as assets_mod

    assert spec.upstream_gated is True
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    # Guard against any accidental network access if the token check were bypassed.
    monkeypatch.setattr(
        assets_mod,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unexpected network call")),
    )
    fn = (
        assets_mod._prepare_da_from_hf
        if spec.scoring_mode == "continuous_rubric"
        else assets_mod._prepare_bmb_from_hf
    )
    with pytest.raises(ValueError, match=r"gated Hugging Face dataset.*HF_TOKEN.*fetch_assets\.py"):
        fn(spec, {"development_cases": [], "validation_cases": []}, tmp_path / "dest")


def test_run_baseline_force_clears_cached_rows_before_rerunning(tmp_path, monkeypatch):
    from tasks.terminus2opt_common import evaluate as eval_mod

    trial = tmp_path / "trial"
    exchange = tmp_path / "exchange"
    (exchange / "in").mkdir(parents=True)
    (exchange / "out").mkdir(parents=True)
    endpoints = ServiceEndpoints("https://t.invalid/v1", "tk", "https://j.invalid/v1", "jk")
    ev = PhaseEvaluator(
        B1_SPEC,
        trial,
        "research",
        exchange,
        tmp_path / "assets",
        "10.248.0.0/20",
        2,
        2,
        endpoints,
    )
    seed_eval_dir = ev.dev / "seed"
    seed_eval_dir.mkdir(parents=True)
    publish(seed_eval_dir / "summary.json", {"status": "completed", "accuracy": 0.0})
    publish(
        seed_eval_dir / "rows.json",
        {"candidate": [{"case_id": "hb044", "repetition": 1, "status": "scored", "score": 0}]},
    )

    saw_stale_rows: list[bool] = []

    def fake_run_batch(*_args, output_dir, **_kwargs):
        saw_stale_rows.append((Path(output_dir) / "rows.json").exists())
        return {
            "candidate": [{"case_id": "hb044", "repetition": 1, "status": "scored", "score": 1}]
        }

    monkeypatch.setattr(eval_mod, "run_batch", fake_run_batch)
    result = asyncio.run(ev.run_baseline(cases=["hb044"], repeats=1, force=True))
    assert saw_stale_rows == [False]
    assert result["accuracy"] == pytest.approx(1.0)


def test_regrade_rejects_job_name_traversal_and_mismatched_staged_harness(tmp_path, monkeypatch):
    from tasks.terminus2opt_common import regrading as reg_mod

    with pytest.raises(SystemExit):
        reg_mod.main(
            B1_SPEC,
            ["--harness", str(seed_dir()), "--job-name", "../escape", "--dry-run"],
        )

    out_dir = tmp_path / "regrade-out"
    staged = out_dir / "harness"
    shutil.copytree(seed_dir(), staged)
    incoming = tmp_path / "incoming-harness"
    shutil.copytree(seed_dir(), incoming)
    (incoming / "extra.py").write_text("VALUE = 1\n", encoding="utf-8")

    monkeypatch.setattr(reg_mod, "verify_prepared_assets", lambda _spec, _root: {})
    monkeypatch.setattr(
        reg_mod,
        "resolve_service_endpoints",
        lambda _env: ServiceEndpoints("https://t.invalid/v1", "tk", "https://j.invalid/v1", "jk"),
    )
    with pytest.raises(ValueError, match="different harness"):
        reg_mod.regrade_harness(
            B1_SPEC,
            harness_dir=incoming,
            output_dir=out_dir,
            assets_dir=tmp_path / "assets",
            network="10.248.0.0/20",
            concurrency=1,
        )


def test_wait_for_squid_ready_raises_on_timeout(monkeypatch):
    from types import SimpleNamespace
    from tasks.terminus2opt_common import docker_runner as dr

    monkeypatch.setattr(dr.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(returncode=1))
    monkeypatch.setattr(dr.time, "sleep", lambda _s: None)
    with pytest.raises(RuntimeError, match="Squid"):
        dr._wait_for_squid_ready("t2opt-egress-dead", attempts=2, delay_sec=0.0)


def test_trial_artifact_reads_and_feedback_export_block_symlinks(tmp_path):
    from tasks.terminus2opt_common import docker_runner as dr
    from tasks.terminus2opt_common.graders import grade_bmb_case, grade_da_case

    secret_dir = tmp_path / "host_secrets"
    secret_dir.mkdir()
    secret_file = secret_dir / "env_secret.txt"
    secret_file.write_text('{"status": "complete", "secret": "TOP_SECRET"}\n', encoding="utf-8")
    (secret_dir / "answer.txt").write_text("SECRET_ANSWER\n", encoding="utf-8")
    (secret_dir / "trace.md").write_text("SECRET_TRACE\n", encoding="utf-8")

    # 1. Symlink at meta-worker.json is rejected without reading host target.
    trial_1 = tmp_path / "trial_1"
    (trial_1 / "logs" / "agent").mkdir(parents=True)
    (trial_1 / "logs" / "agent" / "meta-worker.json").symlink_to(secret_file)
    report_1 = dr._read_trial_worker_report(trial_1 / "logs")
    assert report_1 is not None and report_1["status"] == "invalid_candidate"

    # 2. Directory symlink at logs/artifacts is blocked by both BMB/DA graders and feedback export.
    trial_2 = tmp_path / "trial_2"
    (trial_2 / "logs" / "agent").mkdir(parents=True)
    (trial_2 / "logs" / "agent" / "trajectory.json").symlink_to(secret_file)
    (trial_2 / "logs" / "artifacts").symlink_to(secret_dir)
    (trial_2 / "grading").mkdir(parents=True)
    (trial_2 / "grading" / "evaluation.json").write_text('{"ok": true}\n', encoding="utf-8")

    bmb_row = grade_bmb_case(
        B1_SPEC,
        "hb001",
        {"question": "q", "answer_rubric": "r"},
        worker_report={"status": "complete"},
        answer_path=trial_2 / "logs" / "artifacts" / "answer.txt",
        target_usage={},
        base_url="https://judge.invalid/v1",
        api_key="k",
        logs_root=trial_2 / "logs",
    )
    assert bmb_row["status"] == "missing_or_invalid_submission"
    assert bmb_row["submitted_answer"] is None

    da_row = grade_da_case(
        N1_SPEC,
        "da001",
        "rubric",
        worker_report={"status": "complete"},
        answer_path=trial_2 / "logs" / "artifacts" / "answer.txt",
        trace_path=trial_2 / "logs" / "artifacts" / "trace.md",
        target_usage={},
        base_url="https://judge.invalid/v1",
        api_key="k",
        logs_root=trial_2 / "logs",
    )
    assert da_row["status"] == "empty_submission"
    assert da_row["trace_bytes"] == 0 and da_row["answer_bytes"] == 0

    fb_dir = tmp_path / "feedback"
    dr.export_trial_feedback(trial_2, fb_dir, "hb001", 1)
    assert not (fb_dir / "repeat-01" / "hb001.trajectory.json").exists()
    assert not (fb_dir / "repeat-01" / "hb001.answer.txt").exists()
    assert not (fb_dir / "repeat-01" / "hb001.trace.md").exists()
    assert (fb_dir / "repeat-01" / "hb001.evaluation.json").is_file()


def test_health_gate_treats_400_and_404_as_permanent_error_and_handles_max_completion_tokens():
    import io
    import urllib.error
    from tasks.terminus2opt_common.health_gate import UpstreamHealthGate

    class StaticErrorOpener:
        def __init__(self, code: int, body: bytes = b'{"error": "bad request"}'):
            self.code = code
            self.body = body
            self.payloads: list[dict] = []

        def open(self, req, timeout=0):
            self.payloads.append(json.loads(req.data.decode("utf-8")))
            raise urllib.error.HTTPError(req.full_url, self.code, "err", {}, io.BytesIO(self.body))

    for status_code in (400, 404):
        gate = UpstreamHealthGate(
            "https://proxy.invalid/v1", "k", opener=StaticErrorOpener(status_code)
        )
        assert gate.probe_once("gpt-6.1-sol") == "permanent_error"
        assert gate.wait_until_healthy("gpt-6.1-sol", backoffs=(0.0,)) is False

    # Official OpenAI reasoning models send max_completion_tokens directly.
    class OkOpener:
        def __init__(self):
            self.payloads: list[dict] = []

        def open(self, req, timeout=0):
            self.payloads.append(json.loads(req.data.decode("utf-8")))

            class Resp:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

                def read(self):
                    return b'{"choices":[{"message":{"content":"ok"}}]}'

            return Resp()

    openai_opener = OkOpener()
    openai_gate = UpstreamHealthGate("https://api.openai.com/v1", "k", opener=openai_opener)
    assert openai_gate.probe_once("gpt-6.1-sol") == "healthy"
    assert "max_completion_tokens" in openai_opener.payloads[0]
    assert "max_tokens" not in openai_opener.payloads[0]

    # Non-OpenAI proxy rejecting max_tokens falls back automatically to max_completion_tokens.
    class FallbackOpener:
        def __init__(self):
            self.payloads: list[dict] = []

        def open(self, req, timeout=0):
            payload = json.loads(req.data.decode("utf-8"))
            self.payloads.append(payload)
            if "max_tokens" in payload:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(
                        b'{"error":{"message":"Use max_completion_tokens instead of max_tokens"}}'
                    ),
                )

            class Resp:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

                def read(self):
                    return b'{"choices":[{"message":{"content":"ok"}}]}'

            return Resp()

    fb_opener = FallbackOpener()
    fb_gate = UpstreamHealthGate("https://proxy.invalid/v1", "k", opener=fb_opener)
    assert fb_gate.probe_once("gpt-6.1-sol") == "healthy"
    assert len(fb_opener.payloads) == 2
    assert "max_tokens" in fb_opener.payloads[0]
    assert "max_completion_tokens" in fb_opener.payloads[1]


def test_da_grader_uses_max_completion_tokens_for_openai_and_fallback(tmp_path, monkeypatch):
    import io
    import urllib.error
    from types import SimpleNamespace
    from tasks.terminus2opt_common import graders as g_mod

    fake_upstream = SimpleNamespace(
        _build_prompt=lambda rubric, trace, ans: f"{rubric}|{trace}|{ans}",
        _score=lambda text, rubric: (80, {"c1": 80}, text),
        Unscored=RuntimeError,
    )
    monkeypatch.setattr(g_mod, "load_verified_da_llm_judge", lambda: fake_upstream)

    sent_payloads: list[dict] = []

    class FakeOpener:
        def open(self, req, timeout=0):
            payload = json.loads(req.data.decode("utf-8"))
            sent_payloads.append(payload)
            if "max_tokens" in payload:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    {},
                    io.BytesIO(
                        b'{"error":{"message":"Unsupported parameter: max_tokens. Use max_completion_tokens."}}'
                    ),
                )

            class Resp:
                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

                def read(self):
                    return json.dumps(
                        {
                            "model": "gpt-6.1-sol",
                            "choices": [{"message": {"content": "good"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                        }
                    ).encode("utf-8")

            return Resp()

    monkeypatch.setattr(g_mod, "build_direct_opener", lambda _url: FakeOpener())
    score, total, _, _, _ = g_mod.grade_da_outputs(
        N1_SPEC,
        "rubric",
        "trace",
        "answer",
        base_url="https://proxy.invalid/v1",
        api_key="k",
        grading_dir=tmp_path / "grading",
    )
    assert score == pytest.approx(0.8)
    assert total == 80
    assert len(sent_payloads) == 2
    assert "max_tokens" in sent_payloads[0]
    assert "max_completion_tokens" in sent_payloads[1]
    assert "max_completion_tokens" in json.loads(
        (tmp_path / "grading" / "judge_request.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.task_dir)
def test_wait_sec_normalizes_harbor_float_timeouts(spec, tmp_path, monkeypatch):
    import importlib.util
    import sys
    import types
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from tasks.terminus2opt_common.launcher import build_config
    from tasks.terminus2opt_task_b.environment import TaskEnvironment as TaskBEnv
    from tasks.terminus2opt_task_n.environment import TaskEnvironment as TaskNEnv

    cfg = build_config(spec, {"name": "claude-code"}, {})
    env_kwargs = cfg["environment"]["kwargs"]
    assert type(env_kwargs["research_seconds"]) is int
    assert type(env_kwargs["final_seconds"]) is int

    env_cls = TaskBEnv if spec.task_dir == "terminus2opt_task_b" else TaskNEnv
    task_config = Task(spec.root).config
    trial_dir = tmp_path / "trial"

    research_env = env_cls(
        environment_dir=spec.root / "environment",
        environment_name=f"{spec.task_dir}-research",
        session_id="test-wait-research",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task_config.environment,
        research_seconds=14400.0,
        final_seconds=28800.0,
    )
    assert research_env._runtime_overlay()["services"]["main"]["environment"] == {
        "HB_T2OPT_WAIT_SEC": "14400"
    }

    verifier_env = env_cls(
        environment_dir=spec.root / "tests",
        environment_name=f"{spec.task_dir}-test",
        session_id="test-wait-verifier",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task_config.verifier.environment,
        research_seconds=14400.0,
        final_seconds=28800.0,
    )
    assert verifier_env._runtime_overlay()["services"]["main"]["environment"] == {
        "HB_T2OPT_WAIT_SEC": "28800"
    }

    # Verify container bench.py and grade.py both tolerate float strings like "28800.0".
    seen_timeouts: list[int] = []
    fake_exchange = types.ModuleType("exchange")

    def fake_request(_root, message, timeout_sec):
        seen_timeouts.append(timeout_sec)
        if message.get("action") == "finalize":
            return {"status": "completed", spec.metric: 0.05}
        return {"status": "ready"}

    fake_exchange.request = fake_request
    monkeypatch.setitem(sys.modules, "exchange", fake_exchange)
    monkeypatch.setenv("HB_T2OPT_WAIT_SEC", "28800.0")

    def load_script(path: Path, mod_name: str):
        mod_spec = importlib.util.spec_from_file_location(mod_name, path)
        assert mod_spec is not None and mod_spec.loader is not None
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        return module

    bench_mod = load_script(spec.root / "environment" / "bench.py", f"_test_bench_{spec.task_dir}")
    monkeypatch.setattr(sys, "argv", ["bench", "status"])
    assert bench_mod.main() == 0

    grade_mod = load_script(spec.root / "tests" / "grade.py", f"_test_grade_{spec.task_dir}")
    fake_verifier_dir = tmp_path / "verifier-logs"
    monkeypatch.setattr(
        grade_mod,
        "Path",
        lambda p: fake_verifier_dir if p == "/logs/verifier" else Path(p),
    )
    assert grade_mod.main() == 0
    assert json.loads((fake_verifier_dir / "reward.json").read_text(encoding="utf-8")) == {
        spec.metric: 0.05
    }
    assert seen_timeouts == [28800, 28800]
    assert all(type(t) is int for t in seen_timeouts)


def test_prepare_da_from_hf_uses_repo_root_escapes_filenames_and_handles_http_errors(
    tmp_path, monkeypatch
):
    import io
    import urllib.error
    from tasks.terminus2opt_common import assets as assets_mod

    mini_manifest = {
        "schema_version": 1,
        "task": "terminus2opt_task_n",
        "benchmark": "BiomniBench-DA",
        "roster_version": "test",
        "development_cases": ["da-20-3"],
        "validation_cases": ["da-13-3"],
        "smoke_cases": ["da-20-3"],
        "case_digests": {},
    }

    # 1. Primary repo-root listing (<cid>/...) + URL encoding of spaces/parentheses + 404 fallback.
    # Isolate the unit test from host HF_ENDPOINT mirrors so the default URL assertion is deterministic.
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.setattr(assets_mod, "_hf_token", lambda: "tok_test")
    listed_subpaths: list[str] = []
    downloaded_urls: list[str] = []

    def fake_list_tree(repo, rev, subpath, token, *, api_base=assets_mod.HF_API_BASE):
        assert repo == "phylobio/BiomniBench-DA"
        assert rev == "main"
        assert token == "tok_test"
        listed_subpaths.append(subpath)
        if subpath == "da-20-3":
            return [
                {"type": "file", "path": "da-20-3/instruction.md"},
                {"type": "file", "path": "da-20-3/tests/rubric.txt"},
                {"type": "file", "path": "da-20-3/tests/llm_judge.py"},
                {
                    "type": "file",
                    "path": "da-20-3/environment/data/DE_results_Trichostatin A_95.csv",
                },
            ]
        if subpath == "da-13-3":
            raise urllib.error.HTTPError("https://hf.invalid", 404, "Not Found", {}, io.BytesIO())
        if subpath == "tasks/da-13-3":
            return [
                {"type": "file", "path": "tasks/da-13-3/instruction.md"},
                {"type": "file", "path": "tasks/da-13-3/tests/rubric.txt"},
                {
                    "type": "file",
                    "path": "tasks/da-13-3/environment/data/table(Supplementary Table 4).csv",
                },
            ]
        raise AssertionError(f"Unexpected subpath: {subpath}")

    def fake_download(url, destination, *, token=""):
        assert token == "tok_test"
        downloaded_urls.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(f"payload:{destination.name}\n", encoding="utf-8")

    monkeypatch.setattr(assets_mod, "_hf_list_tree", fake_list_tree)
    monkeypatch.setattr(assets_mod, "_download_file", fake_download)

    dest = tmp_path / "da-out"
    digests = assets_mod._prepare_da_from_hf(N1_SPEC, mini_manifest, dest)
    assert listed_subpaths == ["da-20-3", "da-13-3", "tasks/da-13-3"]
    assert set(digests) == {"da-20-3", "da-13-3"}
    assert any("Trichostatin%20A_95.csv" in u for u in downloaded_urls)
    assert any("table%28Supplementary%20Table%204%29.csv" in u for u in downloaded_urls)
    assert all("llm_judge.py" not in u for u in downloaded_urls)
    assert (
        dest / "assets/infer/data_by_case/da-20-3/data/DE_results_Trichostatin A_95.csv"
    ).is_file()
    assert (dest / "assets/infer/dev_rubrics/da-20-3.txt").is_file()
    assert (dest / "evaluate/data_by_case/da-13-3/data/table(Supplementary Table 4).csv").is_file()
    assert (dest / "evaluate/data_by_case/da-13-3/rubric.txt").is_file()

    # 2. HTTP 403 from HF tree API surfaces actionable gated-terms RuntimeError.
    def fail_403(*_args, **_kwargs):
        raise urllib.error.HTTPError("https://hf.invalid", 403, "Forbidden", {}, io.BytesIO())

    monkeypatch.setattr(assets_mod, "_hf_list_tree", fail_403)
    with pytest.raises(
        RuntimeError, match="https://huggingface.co/datasets/phylobio/BiomniBench-DA"
    ):
        assets_mod._prepare_da_from_hf(N1_SPEC, mini_manifest, tmp_path / "da-403")
