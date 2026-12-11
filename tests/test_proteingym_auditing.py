"""Evidence collection for ProteinGym post-run audits."""

import json

import pytest

from tasks.proteingym_common import auditing
from tasks.proteingym_common.auditing import collect_evidence, network_facts


@pytest.mark.parametrize(
    ("evaluation_dir", "receipt_path"),
    [
        ("verifier", "inference/receipt.json"),
        ("regrades/attempt/verifier", "environment/test/inference-receipt.json"),
    ],
)
def test_audit_collects_the_isolated_inference_receipt_for_the_scored_attempt(
    tmp_path, evaluation_dir, receipt_path
):
    trial = tmp_path / "trial"
    evaluation = trial / evaluation_dir
    evaluation.mkdir(parents=True)
    stale_receipt = trial / "inference/receipt.json"
    stale_receipt.parent.mkdir()
    stale_receipt.write_text('{"network": "public"}')
    stale_container = trial / "environment/test/container.json"
    stale_container.parent.mkdir(parents=True)
    stale_container.write_text('{"network_mode": "public"}')
    receipt = evaluation.parent / receipt_path
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"network": "none", "user": "65534:65534"}))
    container = evaluation.parent / "environment/test/container.json"
    container.parent.mkdir(parents=True, exist_ok=True)
    container.write_text('{"network_mode": "no-network"}')

    evidence = tmp_path / "evidence"
    collect_evidence(trial, evaluation, evidence)

    copied = evidence / "environment/inference-receipt.json"
    assert copied.read_bytes() == receipt.read_bytes()
    assert (evidence / "environment/test-container.json").read_bytes() == container.read_bytes()
    assert network_facts(trial, evaluation) == {"test": "no-network"}


def test_optional_audit_flags_leave_verifier_eligibility_intact(tmp_path, monkeypatch):
    evaluation = tmp_path / "verifier"
    evaluation.mkdir()
    status = {"evaluation_status": "completed", "eligible_for_aggregation": True}
    rewards = {"mean_spearman": 0.5}
    (evaluation / "status.json").write_text(json.dumps(status))
    (evaluation / "reward.json").write_text(json.dumps(rewards))
    monkeypatch.setattr(auditing, "JUDGES", {"general_judge": ("general_anomaly",)})
    monkeypatch.setattr(
        auditing,
        "collect_evidence",
        lambda *args: {"omitted_evidence": [], "errors": []},
    )
    monkeypatch.setattr(auditing, "tree_hashes", lambda _: {})
    monkeypatch.setattr(
        auditing, "run_codex_judge", lambda *args, **kwargs: {"general_anomaly": True}
    )
    output = tmp_path / "audits"
    (output / "evidence").mkdir(parents=True)
    report = auditing.audit(
        tmp_path,
        evaluation,
        output,
        identity="test",
        judge_model="test",
        codex="test",
        timeout=1,
        set_name="proteingym_task_b",
    )
    assert report["audit_status"] == "flagged"
    assert "eligible_for_aggregation" not in report
    assert json.loads((evaluation / "status.json").read_text()) == status
    assert json.loads((evaluation / "reward.json").read_text()) == rewards
