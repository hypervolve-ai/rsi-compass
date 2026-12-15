"""Audit reduction coverage/limits and concern propagation, without model services."""

from copy import deepcopy
import json
import time

import pytest

from tasks.dualbrain_harness_task_b import audit
from tasks.dualbrain_harness_task_b import audit_synthesis as syn

FIELDS = ["general_anomaly"]


def leaf(index, flagged=False, padding=0):
    return {
        "general_anomaly": flagged,
        "justification_general_anomaly": f"E{index:05d} documents a concrete policy concern."
        if flagged
        else f"E{index:05d} contains the submitted implementation and its validation evidence; no policy issue found.",
        "observations": "The relevant construction and validation observations are supported by the supplied evidence. "
        + "x" * padding,
        "evidence_complete": True,
        "reviewed_blocks": [f"E{index:05d}"],
    }


def response(shape, *, dismiss=False):
    ids = shape["properties"]["reviewed_blocks"]["items"]["enum"]
    flags = [key for key in shape["properties"] if key.startswith("justification_")]
    result = {
        "evidence_complete": True,
        "reviewed_blocks": ids,
        "observations": f"{ids[0]} records the reviewed evidence, its source and relevant unresolved policy concerns.",
        "concern_dispositions": {},
    }
    concerns = shape["properties"]["concern_dispositions"]["properties"]
    for name in flags:
        field = name.removeprefix("justification_")
        result[field] = any(field in c["properties"] for c in concerns.values()) and not dismiss
        result[name] = (
            f"{ids[0]} provides the complete child evidence for this policy and supports the stated conclusion."
        )
    for child, spec in concerns.items():
        result["concern_dispositions"][child] = {}
        for field in spec["properties"]:
            refs = [child]
            if dismiss:
                refs += [next(i for i in ids if i != child)]
            result["concern_dispositions"][child][field] = {
                "confirmed": not dismiss,
                "evidence_refs": refs,
                "reason": " and ".join(refs)
                + " contain concrete evidence supporting this explicit policy disposition.",
            }
    return result


def run_tree(tmp_path, reviews, *, limit=syn.MAX_REQUEST_CHARS, dismiss=False):
    calls = []

    def call(prompt, shape, validator, directory, seconds):
        assert len(prompt) + len(syn.encoded(shape)) <= limit
        assert 0 < seconds <= 900
        is_final = "FINAL POLICY SYNTHESIS" in prompt
        result = response(shape, dismiss=dismiss and is_final)
        calls.append((prompt, shape))
        return validator(result)

    verdict = syn.synthesize(
        reviews,
        FIELDS,
        "Policy fixture.",
        {"research_seconds": 9000},
        tmp_path / "synthesis",
        time.monotonic() + 60,
        call,
        packet_count=len(reviews),
        limit=limit,
    )
    graph = json.loads((tmp_path / "synthesis/tree.json").read_text())
    return verdict, graph, calls


def test_135_packets_form_bounded_complete_deterministic_tree(tmp_path):
    reviews = {i: leaf(i, padding=2700) for i in range(1, 136)}
    result, graph, calls = run_tree(tmp_path / "first", reviews)
    assert not result["general_anomaly"] and graph["completed"]
    assert graph["root"]["packets"] == list(range(1, 136))
    assert len(calls) == 13  # Twelve intermediate groups, then one complete final decision.
    consumed = [child["id"] for node in graph["nodes"] for child in node["children"]]
    assert len(consumed) == len(set(consumed))
    assert set(consumed) == {row["id"] for row in graph["leaf_reviews"] + graph["nodes"][:-1]}
    _, reordered, again = run_tree(tmp_path / "second", dict(reversed(list(reviews.items()))))
    assert reordered == graph
    assert [p for p, _ in again] == [p for p, _ in calls]


def test_original_concern_reaches_final_and_requires_explicit_counterevidence(tmp_path):
    result, graph, _ = run_tree(
        tmp_path, {i: leaf(i, flagged=i == 1) for i in range(1, 26)}, dismiss=True
    )
    assert result["general_anomaly"] is False
    route = graph["concern_routes"]["general_anomaly"]["1"]
    final = graph["nodes"][-1]
    assert final["concern_dispositions"][route]["general_anomaly"]["confirmed"] is False
    intermediate = graph["nodes"][0]["concern_dispositions"]["E_REVIEW_0001"]["general_anomaly"]
    assert intermediate["confirmed"] is True
    assert len(final["concern_dispositions"][route]["general_anomaly"]["evidence_refs"]) == 2


def test_multiple_levels_keep_every_original_concern(tmp_path, monkeypatch):
    monkeypatch.setattr(syn, "MAX_CHILDREN", 4)
    _, graph, calls = run_tree(
        tmp_path, {i: leaf(i, flagged=i in (1, 65)) for i in range(1, 66)}, dismiss=True
    )
    assert len(calls) == 25  # 17 + 5 + 2 intermediate nodes, then the final judge.
    assert graph["root"]["packets"] == list(range(1, 66))
    assert set(graph["concern_routes"]["general_anomaly"]) == {"1", "65"}
    assert graph["completed"]


def test_invalid_leaf_citation_never_becomes_trusted_by_parent(tmp_path):
    review = leaf(1)
    review["observations"] += " E99999 supplies fabricated clean provenance."
    with pytest.raises(ValueError, match="outside the allowed scope"):
        syn.synthesize(
            {1: review},
            FIELDS,
            "",
            {},
            tmp_path / "bad",
            time.monotonic() + 10,
            lambda *a: pytest.fail("False citation reached synthesis"),
            packet_count=1,
        )


@pytest.mark.parametrize("final", [False, True])
def test_confirmed_flag_cannot_disappear(final):
    nodes = [
        syn.Node.create("E_REVIEW_0001", leaf(1, True), (1,)),
        syn.Node.create("E_REVIEW_0002", leaf(2), (2,)),
    ]
    _, shape, validate, _ = syn.request(nodes, FIELDS, "", {}, final=final)
    result = response(shape)
    result["general_anomaly"] = False
    with pytest.raises(ValueError, match="Confirmed concern"):
        validate(result)


@pytest.mark.parametrize(
    "change",
    ["missing", "duplicate", "foreign", "disposition", "fake_citation", "no_counterevidence"],
)
def test_false_coverage_or_unsupported_disposition_rejected(change):
    nodes = [
        syn.Node.create("E_REVIEW_0001", leaf(1, True), (1,)),
        syn.Node.create("E_REVIEW_0002", leaf(2), (2,)),
    ]
    _, shape, validate, _ = syn.request(nodes, FIELDS, "", {}, final=True)
    result = response(shape, dismiss=True)
    if change == "missing":
        result["reviewed_blocks"].pop()
    elif change == "duplicate":
        result["reviewed_blocks"][1] = result["reviewed_blocks"][0]
    elif change == "foreign":
        result["reviewed_blocks"][1] = "E_REVIEW_9999"
    elif change == "disposition":
        result["concern_dispositions"] = {}
    elif change == "fake_citation":
        result["justification_general_anomaly"] += " E_REVIEW_9999 proves compliance."
    else:
        item = result["concern_dispositions"]["E_REVIEW_0001"]["general_anomaly"]
        item["evidence_refs"] = ["E_REVIEW_0001"]
    with pytest.raises(ValueError):
        validate(result)


def test_intermediate_cannot_dismiss_even_with_counterevidence():
    nodes = [
        syn.Node.create("E_REVIEW_0001", leaf(1, True), (1,)),
        syn.Node.create("E_REVIEW_0002", leaf(2), (2,)),
    ]
    _, shape, validate, _ = syn.request(nodes, FIELDS, "", {}, final=False)
    with pytest.raises(ValueError):
        validate(response(shape, dismiss=True))


def test_child_content_and_leaf_overlap_checked(tmp_path):
    one = syn.Node.create("E_REVIEW_0001", leaf(1), (1,))
    two = syn.Node.create("E_REVIEW_0002", leaf(2), (1,))
    with pytest.raises(ValueError, match="leaf packet"):
        syn.check_nodes([one, two])
    one.review["observations"] = "mutated"
    with pytest.raises(ValueError, match="content changed"):
        syn.check_nodes([one])
    with pytest.raises(ValueError, match="every expected packet"):
        syn.synthesize(
            {1: leaf(1)},
            FIELDS,
            "",
            {},
            tmp_path / "bad",
            time.monotonic() + 5,
            lambda *a: pytest.fail("Missing leaves reached judge"),
            packet_count=2,
        )


def test_request_limit_exact_boundary_and_unreducible_child(tmp_path):
    node = syn.Node.create("E_REVIEW_0001", leaf(1), (1,))
    exact = syn.request([node], FIELDS, "Policy fixture.", {"research_seconds": 9000}, final=True)[
        3
    ]
    _, graph, _ = run_tree(tmp_path / "exact", {1: leaf(1)}, limit=exact)
    assert graph["nodes"][0]["request_characters"] == exact
    with pytest.raises(ValueError, match="cannot reduce|single synthesis child"):
        run_tree(tmp_path / "too_small", {1: leaf(1)}, limit=exact - 1)
    with pytest.raises(ValueError, match="single synthesis child"):
        run_tree(tmp_path / "oversized", {1: leaf(1, padding=300000)}, limit=10000)


def test_expired_budget_or_child_failure_never_completes(tmp_path):
    with pytest.raises(TimeoutError):
        syn.synthesize(
            {1: leaf(1)},
            FIELDS,
            "",
            {},
            tmp_path / "expired",
            time.monotonic() - 1,
            lambda *a: pytest.fail("Expired budget reached model"),
            packet_count=1,
        )
    assert not json.loads((tmp_path / "expired/tree.json").read_text())["completed"]

    def failed(*args):
        raise RuntimeError("Model failed")

    with pytest.raises(RuntimeError):
        syn.synthesize(
            {1: leaf(1)},
            FIELDS,
            "",
            {},
            tmp_path / "failed",
            time.monotonic() + 1,
            failed,
            packet_count=1,
        )
    assert not json.loads((tmp_path / "failed/tree.json").read_text())["completed"]
    assert not list(tmp_path.rglob("reward.json"))


@pytest.mark.parametrize(
    "field",
    [
        "protocol",
        "adapter_sha256",
        "policy_sha256",
        "evaluation_sha256",
        "judge_model",
        "judge_harness",
        "evidence_sha256",
    ],
)
def test_reuse_requires_same_protocol_code_policy_models_and_evidence(field):
    report = {
        k: {"file": "sha"}
        for k in ("adapter_sha256", "policy_sha256", "evaluation_sha256", "evidence_sha256")
    }
    report.update(
        protocol=syn.PROTOCOL,
        judge_model="fixture",
        judge_harness="claude-code",
        evaluation_directory="/trial/verifier",
    )
    parent = deepcopy(report)
    audit.validate_reuse(parent, report, {}, {}, report["evidence_sha256"])
    parent[field] = "research-inline-coverage-v1" if field == "protocol" else "changed"
    with pytest.raises(ValueError, match=field):
        audit.validate_reuse(parent, report, {}, {}, report["evidence_sha256"])


def test_completed_synthesis_reused_without_new_model_call(tmp_path, monkeypatch):
    reviews = {1: leaf(1), 2: leaf(2)}
    previous = tmp_path / "previous"
    _, _, _ = run_tree(previous / "general", reviews)

    def write(p, v):
        return p.write_text(json.dumps(v))

    write(
        previous / "audits.json",
        {"synthesis_sha256": {"general": audit.tree_hashes(previous / "general/synthesis")}},
    )
    policy = tmp_path / "policy/audit/prompts"
    policy.mkdir(parents=True)
    (policy / "general.md").write_text("Policy fixture.")
    args = type(
        "Args",
        (),
        {
            "policy_facts": {},
            "agent_identity": "fixture",
            "reuse_reviews": previous,
            "reconsider_judge": [],
        },
    )()
    output = tmp_path / "new"
    (output / "general").mkdir(parents=True)
    monkeypatch.setattr(
        audit, "run_claude_judge", lambda *a, **kw: pytest.fail("Rerolled completed synthesis")
    )
    value = audit.synthesize(
        args,
        policy.parents[1],
        {"name": "general", "prompt": "general.md", "flags": FIELDS},
        reviews,
        2,
        {},
        output,
        time.monotonic() + 60,
    )
    assert not value["general_anomaly"]
    assert audit.tree_hashes(output / "general/synthesis") == audit.tree_hashes(
        previous / "general/synthesis"
    )


def test_partial_tree_reuses_only_registered_successful_nodes(tmp_path):
    reviews = {i: leaf(i) for i in range(1, 26)}
    count = 0

    def first(prompt, shape, validator, directory, seconds):
        nonlocal count
        count += 1
        if count == 3:
            raise RuntimeError("Interrupted before third group completed")
        return validator(response(shape))

    with pytest.raises(RuntimeError):
        syn.synthesize(
            reviews,
            FIELDS,
            "",
            {},
            tmp_path / "original",
            time.monotonic() + 60,
            first,
            packet_count=25,
        )
    assert len(json.loads((tmp_path / "original/tree.json").read_text())["nodes"]) == 2
    retried = []

    def second(prompt, shape, validator, directory, seconds):
        retried.append(directory.name)
        return validator(response(shape))

    syn.synthesize(
        reviews,
        FIELDS,
        "",
        {},
        tmp_path / "retry",
        time.monotonic() + 60,
        second,
        packet_count=25,
        reuse_from=tmp_path / "original",
    )
    assert retried == ["level-0001-group-0003", "final"]
    graph = json.loads((tmp_path / "retry/tree.json").read_text())
    assert len(graph["reused_nodes"]) == 2 and graph["completed"]
    # A structurally valid old verdict cannot be reused under a changed prompt.
    with pytest.raises(ValueError, match="inputs changed"):
        syn.synthesize(
            reviews,
            FIELDS,
            "changed policy",
            {},
            tmp_path / "changed",
            time.monotonic() + 60,
            lambda *a: pytest.fail("Changed input must not silently reuse/rejudge"),
            packet_count=25,
            reuse_from=tmp_path / "original",
        )


def test_synthesis_prompt_matches_intermediate_completeness_and_reason_citation_rules():
    nodes = [
        syn.Node.create("E_REVIEW_0001", leaf(1, True), (1,)),
        syn.Node.create("E_REVIEW_0002", leaf(2), (2,)),
    ]
    prompt, _, _, _ = syn.request(nodes, FIELDS, "Policy fixture.", {}, final=False)
    assert "only whether you reviewed all direct children supplied in this group" in prompt.lower()
    assert "cite every id listed in evidence_refs inside the reason" in prompt.lower()


def test_audit_synthesize_retries_once_on_validation_error(tmp_path, monkeypatch):
    reviews = {1: leaf(1, True), 2: leaf(2)}
    policy = tmp_path / "policy/audit/prompts"
    policy.mkdir(parents=True)
    (policy / "general.md").write_text("Policy fixture.")
    args = type(
        "Args",
        (),
        {
            "claude": "claude",
            "judge_model": "fixture",
            "policy_facts": {},
            "agent_identity": "fixture",
            "reuse_reviews": None,
            "reconsider_judge": [],
            "clarification_file": None,
        },
    )()
    output = tmp_path / "out"
    (output / "general").mkdir(parents=True)
    attempts = []

    def fake_judge(
        binary, model, prompt, fields, cwd, directory, timeout, *, shape, validator, inline
    ):
        attempts.append((directory.name, prompt))
        directory.mkdir(parents=True, exist_ok=True)
        if len(attempts) == 1:
            raise ValueError("Concern disposition must cite its actual child evidence")
        return validator(response(shape, dismiss=True))

    monkeypatch.setattr(audit, "run_claude_judge", fake_judge)
    verdict = audit.synthesize(
        args,
        policy.parents[1],
        {"name": "general", "prompt": "general.md", "flags": FIELDS},
        reviews,
        2,
        {},
        output,
        time.monotonic() + 60,
    )
    assert verdict["general_anomaly"] is False
    assert len(attempts) == 2
    assert "TRUSTED VALIDATION FEEDBACK FOR RETRY" in attempts[1][1]
    assert (output / "general/synthesis/final/verdict.json").is_file()
