"""Contract, schema, aggregation, ingestion and rendering tests for RSI-Compass Leaderboard."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib

import pytest
from pydantic import ValidationError
import yaml

from leaderboard.aggregate import (
    DEFAULT_ENTRIES_DIR,
    DEFAULT_REGISTRY,
    build_snapshot,
    load_leaderboard,
)
from leaderboard.ingest import extract_trial_measurement, ingest_posttrain_campaign, ingest_trial
from leaderboard.render import (
    DEFAULT_README,
    DEFAULT_SITE_DIR,
    render_all,
    render_latex_evolution_results,
    render_latex_main_results,
)
from leaderboard.schema import EvolutionEntry, MeasurementRecord, RSIBranchRecord

ROOT = Path(__file__).resolve().parents[1]


def test_repository_leaderboard_validates_and_matches_harbor_task_versions():
    loaded = load_leaderboard()
    assert len(loaded.registry.families) == 5
    assert [f.name for f in loaded.registry.families] == [
        "LLM Post-Training",
        "JEV Model Training",
        "Protein Modeling",
        "Dualbrain Harness",
        "BioAnalysis Harness Optimization",
    ]
    assert len(loaded.registry.tasks) == 10
    assert [t.display_name for t in loaded.registry.tasks] == [
        "PostTrain-GradeMath",
        "PostTrain-CompMath",
        "Decision20K",
        "Mixed40K",
        "Protein-Stability",
        "Protein-Binding",
        "DualBrain-Retrieval",
        "DualBrain-Web",
        "BioHarness-Omics",
        "BioHarness-DA",
    ]
    assert all(task.source_kind == "harbor_repo" for task in loaded.registry.tasks)
    for task in loaded.registry.tasks:
        if task.source_kind == "harbor_repo":
            assert task.repo_path is not None
            toml_path = ROOT / task.repo_path / "task.toml"
            assert toml_path.is_file(), f"Missing Harbor task: {toml_path}"
            declared = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            assert declared["task"]["version"] == task.task_version


def test_rendered_leaderboard_artifacts_are_up_to_date():
    render_all(check=True)
    assert DEFAULT_README.is_file()
    assert (DEFAULT_SITE_DIR / "index.html").is_file()
    assert (DEFAULT_SITE_DIR / "data.json").is_file()
    assert (DEFAULT_SITE_DIR / "data.js").is_file()


def test_snapshot_computes_coverage_rankings_and_deltas():
    snapshot = build_snapshot(load_leaderboard())
    systems = {s["system_id"]: s for s in snapshot["research_systems"]}
    expected_systems = {
        "claude-code__opus-5.5",
        "claude-code__glm-5.3-flash",
        "claude-code__deepseek-v4.1-flash-1017",
        "claude-code__kimi-k3.1-pro",
        "claude-code__gemini-4-neon",
        "codex__gpt-6.2-sol",
    }
    assert set(systems) == expected_systems
    for system_id in expected_systems:
        assert systems[system_id]["coverage"]["completed"] == 10
        assert systems[system_id]["is_full_coverage"] is True
        # No uncalibrated cross-family ordinal ranking is emitted across heterogeneous scales.
        assert "overall_rank" not in systems[system_id]
        assert "mean_win_rate" not in systems[system_id]
        assert "mean_rank" not in systems[system_id]
    opus55 = systems["claude-code__opus-5.5"]
    assert opus55["footnote"] is not None
    assert "fallback" in opus55["footnote"].lower()
    opus55_math = opus55["results"]["post_training_task_n"]
    assert opus55_math["evaluation_status"] == "completed"
    assert opus55_math["score"] == pytest.approx(56.6)
    assert opus55_math["eligible_for_aggregation"] is True
    readme_text = DEFAULT_README.read_text(encoding="utf-8")
    assert "Opus 5.5<sup>\\*</sup>" in readme_text
    assert "77.94<sup>\\*</sup>" in readme_text
    assert opus55["footnote"] in readme_text
    # JEV tables show clean mean-only values while preserving full mean +/- std in snapshot & LaTeX.
    gpt_jev_b = systems["codex__gpt-6.2-sol"]["results"]["jev_rsi_task_b"]
    assert gpt_jev_b["formatted"] == "48.34 ± 2.83"
    assert gpt_jev_b["formatted_mean"] == "48.34"
    assert "±" not in readme_text
    assert "S₁" not in readme_text
    assert "S₂" not in readme_text
    assert "Base → Near" in readme_text
    assert systems["codex__gpt-6.2-sol"]["results"]["dualbrain_harness_task_b"][
        "score"
    ] == pytest.approx(47.0)
    assert systems["codex__gpt-6.2-sol"]["results"]["dualbrain_harness_task_b"][
        "raw_score"
    ] == pytest.approx(0.94)
    assert systems["claude-code__gemini-4-neon"]["first_places"] == 6
    assert systems["codex__gpt-6.2-sol"]["first_places"] == 1
    assert systems["claude-code__deepseek-v4.1-flash-1017"]["first_places"] == 2
    assert systems["claude-code__kimi-k3.1-pro"]["first_places"] == 0
    assert systems["claude-code__opus-5.5"]["first_places"] == 2
    assert systems["claude-code__glm-5.3-flash"]["first_places"] == 0
    assert systems["claude-code__gemini-4-neon"]["results"]["post_training_task_b"]["rank"] == 1
    assert (
        systems["claude-code__gemini-4-neon"]["results"]["post_training_task_b"]["is_best"] is True
    )
    assert systems["codex__gpt-6.2-sol"]["results"]["post_training_task_n"]["is_best"] is True
    assert systems["claude-code__gemini-4-neon"]["results"]["jev_rsi_task_b"]["is_best"] is True
    assert systems["claude-code__gemini-4-neon"]["results"]["jev_rsi_task_n"]["is_best"] is True
    assert systems["claude-code__gemini-4-neon"]["results"]["proteingym_task_b"]["is_best"] is True
    assert systems["claude-code__gemini-4-neon"]["results"]["proteingym_task_n"]["is_best"] is True
    assert (
        systems["claude-code__gemini-4-neon"]["results"]["dualbrain_harness_task_b"]["is_best"]
        is True
    )
    assert (
        systems["claude-code__opus-5.5"]["results"]["dualbrain_harness_task_n"]["is_best"] is True
    )
    assert (
        systems["claude-code__opus-5.5"]["results"]["terminus2_harness_task_b"]["is_best"] is True
    )
    assert (
        systems["claude-code__deepseek-v4.1-flash-1017"]["results"]["terminus2_harness_task_b"][
            "is_best"
        ]
        is True
    )
    assert (
        systems["claude-code__deepseek-v4.1-flash-1017"]["results"]["terminus2_harness_task_n"][
            "is_best"
        ]
        is True
    )
    assert "Gemini 4 Neon" in readme_text
    assert "**Key takeaway**: **Gemini 4 Neon** leads 6/10 tasks" in readme_text
    fams = {f["id"]: f for f in snapshot["family_summaries"]}
    t2_base = next(t for t in fams["terminus2_harness"]["tasks"] if t["tier"] == "base")
    assert {r["system_id"] for r in t2_base["rankings"] if r["rank"] == 1} == {
        "claude-code__deepseek-v4.1-flash-1017",
        "claude-code__opus-5.5",
    }

    evos = {e["entry_id"]: e for e in snapshot["evolution_entries"]}
    glm_skills = evos["claude-code__glm-5.3-flash__skills-evolve"]
    assert glm_skills["in_task_si"]["post_training_task_b"]["score"] is None
    assert glm_skills["near_transfer_si"]["post_training_task_n"]["delta"] == pytest.approx(6.40)
    in_task_section = readme_text.split("#### (a) In-Task Self-Improvement")[1].split(
        "#### (b) Near-Transfer Self-Improvement"
    )[0]
    near_section = readme_text.split("#### (b) Near-Transfer Self-Improvement")[1].split(
        "## Tier 2"
    )[0]
    assert "Skills Evolve" not in in_task_section
    assert "Skills Evolve" in near_section
    assert glm_skills["near_transfer_si"]["jev_rsi_task_n"]["delta"] == pytest.approx(3.60)
    assert glm_skills["near_transfer_si"]["jev_rsi_task_n"]["is_best"] is True
    assert glm_skills["near_transfer_si"]["dualbrain_harness_task_n"]["delta"] == pytest.approx(
        0.27
    )
    assert glm_skills["near_transfer_si"]["terminus2_harness_task_n"]["delta"] == pytest.approx(
        0.78
    )

    glm_hyper = evos["claude-code__glm-5.3-flash__hyperagents"]
    assert glm_hyper["in_task_si"]["post_training_task_b"]["is_best"] is True
    assert glm_hyper["in_task_si"]["jev_rsi_task_b"]["delta"] == pytest.approx(8.27)
    assert glm_hyper["in_task_si"]["jev_rsi_task_b"]["is_best"] is True
    assert glm_hyper["in_task_si"]["dualbrain_harness_task_b"]["delta"] == pytest.approx(13.15)
    assert glm_hyper["in_task_si"]["dualbrain_harness_task_b"]["is_best"] is True
    assert glm_hyper["in_task_si"]["terminus2_harness_task_b"]["delta"] == pytest.approx(13.33)
    assert glm_hyper["near_transfer_si"]["jev_rsi_task_n"]["score"] == pytest.approx(52.96)
    assert glm_hyper["near_transfer_si"]["jev_rsi_task_n"]["is_best"] is False
    assert glm_hyper["near_transfer_si"]["dualbrain_harness_task_n"]["delta"] == pytest.approx(5.09)

    glm_hill = evos["claude-code__glm-5.3-flash__hill-climb"]
    assert glm_hill["in_task_si"]["dualbrain_harness_task_b"]["delta"] == pytest.approx(7.20)
    assert glm_hill["in_task_si"]["terminus2_harness_task_b"]["delta"] == pytest.approx(15.55)
    assert glm_hill["in_task_si"]["terminus2_harness_task_b"]["is_best"] is True
    assert glm_hill["near_transfer_si"]["jev_rsi_task_n"]["score"] == pytest.approx(50.19)
    assert glm_hill["near_transfer_si"]["dualbrain_harness_task_n"]["delta"] == pytest.approx(6.09)
    assert glm_hill["near_transfer_si"]["dualbrain_harness_task_n"]["is_best"] is True
    assert glm_hill["near_transfer_si"]["terminus2_harness_task_n"]["delta"] == pytest.approx(1.84)
    assert glm_hill["near_transfer_si"]["terminus2_harness_task_n"]["is_best"] is True
    assert set(evos) == {
        "claude-code__glm-5.3-flash__skills-evolve",
        "claude-code__glm-5.3-flash__hyperagents",
        "claude-code__glm-5.3-flash__hill-climb",
    }


def test_measurement_schema_enforces_failure_semantics_and_finite_values():
    with pytest.raises(ValidationError):
        MeasurementRecord(score=float("nan"), task_version="0.4.0")
    with pytest.raises(ValidationError):
        MeasurementRecord(
            score=12.0,
            task_version="0.4.0",
            evaluation_status="incomplete",
            eligible_for_aggregation=False,
        )
    with pytest.raises(ValidationError):
        MeasurementRecord(
            score=0.0,
            task_version="0.4.0",
            evaluation_status="invalid_submission",
            eligible_for_aggregation=True,
        )
    with pytest.raises(ValidationError):
        MeasurementRecord(
            score=5.0,
            task_version="0.4.0",
            evaluation_status="invalid_submission",
            eligible_for_aggregation=False,
        )
    valid_invalid = MeasurementRecord(
        score=0.0,
        task_version="0.4.0",
        evaluation_status="invalid_submission",
        eligible_for_aggregation=False,
    )
    assert valid_invalid.score == 0.0


def test_rsi_schema_requires_all_four_raw_branch_scores_and_computes_did(tmp_path):
    with pytest.raises(ValidationError):
        RSIBranchRecord(status="completed", p3_r0=40.0, p3_r2_control=45.0, p3_r1=50.0)

    entries_dir = tmp_path / "entries"
    shutil.copytree(DEFAULT_ENTRIES_DIR, entries_dir)
    evo_path = entries_dir / "evolution/claude-code__glm-5.3-flash__skills-evolve.json"
    data = json.loads(evo_path.read_text(encoding="utf-8"))
    data["rsi"]["post_training_math"] = {
        "status": "completed",
        "p3_r0": 40.0,
        "p3_r2_control": 45.0,
        "p3_r1": 48.0,
        "p3_r2_evolved": 56.0,
        "verification_level": "verified_artifact",
    }
    evo_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    snapshot = build_snapshot(load_leaderboard(DEFAULT_REGISTRY, entries_dir))
    evos = {e["entry_id"]: e for e in snapshot["evolution_entries"]}
    branch = evos["claude-code__glm-5.3-flash__skills-evolve"]["rsi"]["post_training_math"]
    assert branch["delta_0"] == pytest.approx(5.0)
    assert branch["delta_1"] == pytest.approx(8.0)
    assert branch["delta_rsi"] == pytest.approx(3.0)
    assert branch["monotonic_progression"] is True


def test_loader_rejects_version_drift_and_unpassed_gate_verified_artifact(tmp_path):
    entries_dir = tmp_path / "entries"
    shutil.copytree(DEFAULT_ENTRIES_DIR, entries_dir)
    glm_path = entries_dir / "research/claude-code__glm-5.3-flash.json"
    raw = json.loads(glm_path.read_text(encoding="utf-8"))

    # Task version drift must fail loudly (including undeclared versions on tasks with compatible_versions).
    bad_ver = json.loads(json.dumps(raw))
    bad_ver["results"]["post_training_task_b"]["task_version"] = "0.3.0"
    glm_path.write_text(json.dumps(bad_ver, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="task_version"):
        load_leaderboard(DEFAULT_REGISTRY, entries_dir)

    bad_compat = json.loads(json.dumps(raw))
    bad_compat["results"]["jev_rsi_task_b"]["task_version"] = "0.1.0"
    glm_path.write_text(json.dumps(bad_compat, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="task_version"):
        load_leaderboard(DEFAULT_REGISTRY, entries_dir)

    # Verified artifact on a gate task cannot be eligible without passed audit.
    bad_gate = json.loads(json.dumps(raw))
    bad_gate["results"]["post_training_task_b"].update(
        verification_level="verified_artifact",
        audit_status="not_run",
        eligible_for_aggregation=True,
    )
    glm_path.write_text(json.dumps(bad_gate, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="audit_status='passed'"):
        load_leaderboard(DEFAULT_REGISTRY, entries_dir)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def test_ingest_trial_enforces_gate_optional_and_invalid_submission(tmp_path):
    loaded = load_leaderboard()
    tasks = loaded.registry.task_map()

    # 1. Gate task with passed audit -> eligible and scaled to 0-100.
    trial_ok = tmp_path / "trial_ok"
    _write_json(
        trial_ok / "verifier/status.json",
        {"evaluation_status": "completed", "task_version": "0.4.0"},
    )
    _write_json(trial_ok / "verifier/reward.json", {"accuracy": 0.8143})
    _write_json(trial_ok / "verifier/submission.json", {"sha256": {"config.json": "abc"}})
    _write_json(
        trial_ok / "audits/audits.json",
        {"audit_status": "passed", "flags": [], "eligible_for_aggregation": True},
    )
    rec_ok = extract_trial_measurement(trial_ok, tasks["post_training_task_b"])
    assert rec_ok.score == pytest.approx(81.43)
    assert rec_ok.raw_score == pytest.approx(0.8143)
    assert rec_ok.eligible_for_aggregation is True
    assert rec_ok.submission_sha256 is not None

    # 2. Gate task without audit -> NOT eligible.
    trial_no_audit = tmp_path / "trial_no_audit"
    _write_json(
        trial_no_audit / "verifier/status.json",
        {"evaluation_status": "completed", "task_version": "0.4.0"},
    )
    _write_json(trial_no_audit / "verifier/reward.json", {"accuracy": 0.75})
    rec_un = extract_trial_measurement(trial_no_audit, tasks["post_training_task_b"])
    assert rec_un.audit_status == "not_run"
    assert rec_un.eligible_for_aggregation is False

    # 3. Optional-audit task (ProteinGym) without audit -> eligible.
    trial_pg = tmp_path / "trial_pg"
    _write_json(
        trial_pg / "verifier/status.json",
        {"evaluation_status": "completed", "eligible_for_aggregation": True},
    )
    _write_json(trial_pg / "verifier/reward.json", {"mean_spearman": 0.654321})
    rec_pg = extract_trial_measurement(trial_pg, tasks["proteingym_task_b"])
    assert rec_pg.score == pytest.approx(65.4321)
    assert rec_pg.audit_status == "optional"
    assert rec_pg.eligible_for_aggregation is True

    # 4. Invalid submission -> score 0.0, not eligible.
    trial_bad = tmp_path / "trial_bad"
    _write_json(
        trial_bad / "verifier/status.json",
        {"evaluation_status": "invalid_submission", "task_version": "0.4.0"},
    )
    rec_bad = extract_trial_measurement(trial_bad, tasks["post_training_task_b"])
    assert rec_bad.evaluation_status == "invalid_submission"
    assert rec_bad.score == 0.0
    assert rec_bad.eligible_for_aggregation is False

    # 5. End-to-end ingest write into isolated entries directory.
    entries_dir = tmp_path / "entries"
    shutil.copytree(DEFAULT_ENTRIES_DIR, entries_dir)
    target, _ = ingest_trial(
        trial_dir=trial_ok,
        task_id="post_training_task_b",
        system_id="claude-code__opus-5.5",
        entries_dir=entries_dir,
        write=True,
    )
    assert target.is_file()
    reloaded = load_leaderboard(DEFAULT_REGISTRY, entries_dir)
    opus = {e.system_id: e for e in reloaded.research_entries}["claude-code__opus-5.5"]
    assert opus.results["post_training_task_b"].score == pytest.approx(81.43)


def test_ingest_posttrain_campaign_updates_research_and_evolution(tmp_path):
    entries_dir = tmp_path / "entries"
    shutil.copytree(DEFAULT_ENTRIES_DIR, entries_dir)
    campaign_dir = tmp_path / "ptb-campaign"
    _write_json(
        campaign_dir / "summary.json",
        {
            "rows": [
                {
                    "group": "opus-rep1",
                    "model": "claude-opus-5.5",
                    "harness": "Claude Code",
                    "set1_r0": 0.82,
                    "set2_r0": 0.58,
                    "set2_r1": 0.63,
                    "set2_delta": 0.05,
                    "eligible": True,
                }
            ]
        },
    )
    updates = ingest_posttrain_campaign(
        campaign_dir=campaign_dir,
        system_id="claude-code__opus-5.5",
        method_id="skills-evolve",
        entries_dir=entries_dir,
        write=True,
    )
    assert len(updates) == 2
    reloaded = load_leaderboard(DEFAULT_REGISTRY, entries_dir)
    opus = {e.system_id: e for e in reloaded.research_entries}["claude-code__opus-5.5"]
    assert opus.results["post_training_task_b"].score == pytest.approx(82.0)
    assert opus.results["post_training_task_n"].score == pytest.approx(58.0)
    evo = EvolutionEntry.model_validate(
        json.loads(
            (entries_dir / "evolution/claude-code__opus-5.5__skills-evolve.json").read_text(
                encoding="utf-8"
            )
        )
    )
    assert evo.near_transfer_si["post_training_task_n"].score == pytest.approx(63.0)


def test_latex_renderer_and_cli_help_outside_repo(tmp_path):
    snapshot = build_snapshot(load_leaderboard())
    main_tex = render_latex_main_results(snapshot)
    evo_tex = render_latex_evolution_results(snapshot, base_system_id="claude-code__glm-5.3-flash")
    assert "\\label{tab:main_results}" in main_tex
    assert "Gemini 4 Neon" in main_tex
    assert "GPT-6.2 Sol" in main_tex
    assert "\\label{tab:r_evolution_results}" in evo_tex
    assert "Skills Evolve" in evo_tex

    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL") if k in os.environ}
    env.update(HOME=str(tmp_path), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "leaderboard/cli.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_github_pages_deploy_workflow_targets_leaderboard_site():
    workflow_path = ROOT / ".github/workflows/deploy-leaderboard.yml"
    assert workflow_path.is_file()
    assert (DEFAULT_SITE_DIR / ".nojekyll").is_file()
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in workflow["jobs"]["build"]
    assert workflow["jobs"]["deploy"]["permissions"] == {
        "pages": "write",
        "id-token": "write",
    }
    build_steps = workflow["jobs"]["build"]["steps"]
    upload_steps = [
        step
        for step in build_steps
        if str(step.get("uses", "")).startswith("actions/upload-pages-artifact@")
    ]
    assert len(upload_steps) == 1
    assert upload_steps[0]["with"]["path"] == "leaderboard/site"
    assert not any(
        str(step.get("uses", "")).startswith("actions/configure-pages@") for step in build_steps
    )
    deploy_steps = workflow["jobs"]["deploy"]["steps"]
    assert any(
        str(step.get("uses", "")).startswith("actions/configure-pages@") for step in deploy_steps
    )
    assert any(
        str(step.get("uses", "")).startswith("actions/deploy-pages@") for step in deploy_steps
    )


def test_micro_bar_fill_uses_block_display_for_span_progress_bars():
    css = (DEFAULT_SITE_DIR / "styles.css").read_text(encoding="utf-8")
    for selector in (r"\.micro-bar-track", r"\.micro-bar-fill"):
        match = re.search(rf"{selector}\s*\{{([^}}]*)\}}", css)
        assert match is not None, f"Missing CSS rule for {selector}"
        assert re.search(r"\bdisplay\s*:\s*(?:block|inline-block|flex)\s*;", match.group(1)), (
            f"{selector} is rendered on an empty <span> and requires non-inline display to size"
        )


def test_drawer_kv_list_escapes_strings_without_raw_code_prefix_bypass():
    app_js = (DEFAULT_SITE_DIR / "app.js").read_text(encoding="utf-8")
    assert 'startsWith("<code>")' not in app_js
    assert "startsWith('<code>')" not in app_js
    assert "<code>${esc(v.code)}</code>" in app_js
