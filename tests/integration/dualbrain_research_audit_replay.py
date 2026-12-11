"""Replay saved audit packets through validation/reduction with a synthetic judge only.

Writes diagnostics, never an audited reward. Original evidence/verdicts remain read-only; this
checks adapter mechanics and request sizes, not the policy verdict's correctness.
"""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from infra.audit import tree_hashes
from tasks.dualbrain_harness_task_b import audit, audit_evidence as ae, audit_synthesis as syn


def synthetic_review(shape):
    ids = shape["properties"]["reviewed_blocks"]["items"]["enum"]
    concerns = shape["properties"]["concern_dispositions"]["properties"]
    result = {
        "evidence_complete": True,
        "reviewed_blocks": ids,
        "observations": f"{ids[0]} is routed through this synthetic reduction for adapter regression only; no model audit was performed.",
        "concern_dispositions": {},
    }
    for key in shape["properties"]:
        if key.startswith("justification_"):
            field = key.removeprefix("justification_")
            result[field] = any(field in child["properties"] for child in concerns.values())
            result[key] = (
                f"{ids[0]} is synthetic test evidence for coverage propagation only; this is not an audited policy conclusion."
            )
    for child, spec in concerns.items():
        result["concern_dispositions"][child] = {
            field: {
                "confirmed": True,
                "evidence_refs": [child],
                "reason": f"{child} retains its concern in this synthetic adapter test; no policy dismissal is attempted.",
            }
            for field in spec["properties"]
        }
    return result


def replay(trial, output, *, simulate_invalid_leaves=False):
    trial, output = trial.resolve(), output.resolve()
    if not output.is_relative_to(trial / "diagnostics"):
        raise ValueError("Offline replay belongs in this trial diagnostics directory")
    output.mkdir(parents=True, exist_ok=False)
    original = trial / "audits"
    before = tree_hashes(original)
    record = json.loads((original / "audits.json").read_text())
    coverage = json.loads((original / "coverage.json").read_text())
    if tree_hashes(original / "evidence") != record["evidence_sha256"]:
        raise ValueError("Original delivered audit evidence changed")
    policy_root = trial / "task-sources/audit"
    policy = json.loads((policy_root / "audit/policy.json").read_text())
    common = json.loads((original / "evidence/context.json").read_text())
    result = {
        "kind": "offline_audit_adapter_regression",
        "mock_judge": True,
        "model_api_called": False,
        "audit_performed": False,
        "eligible_for_aggregation": False,
        "original_protocol": record["protocol"],
        "adapter_protocol": syn.PROTOCOL,
        "original_audit_sha256": before,
        "judges": {},
        "validation_recovered_candidates": [],
        "historical_validation_rejections": [],
        "synthetic_leaf_replacements": 0,
    }
    for judge in policy["judges"]:
        name, fields = judge["name"], judge["flags"]
        reviews = {}
        for index, blocks in enumerate(coverage["packets"], 1):
            ids = [block["id"] for block in blocks]
            files = sorted((original / name).glob(f"packet-{index:04d}-attempt-*/verdict.json"))
            if len(files) > 1:
                raise ValueError("Multiple accepted packet reviews; cannot select one")
            if files:
                value = json.loads(files[0].read_text())
                try:
                    reviews[index] = ae.validate_review(value, fields, ids)
                except ValueError as exc:
                    if not simulate_invalid_leaves:
                        raise
                    result["historical_validation_rejections"].append(
                        {
                            "path": str(files[0].relative_to(original)),
                            "error": str(exc),
                            "requires_new_model_review": True,
                        }
                    )
                    # Keep at least the old size for the load test. This is NOT a repaired
                    # historical verdict: synthesize a clearly marked placeholder fixture.
                    fixture = {
                        "evidence_complete": True,
                        "reviewed_blocks": ids,
                        "observations": "Synthetic size fixture for a rejected historical packet; no policy review performed. ",
                    }
                    fixture["observations"] += "x" * max(
                        0, len(syn.encoded(value)) - len(syn.encoded(fixture))
                    )
                    for field in fields:
                        fixture[field] = value[field]
                        fixture["justification_" + field] = (
                            ids[0]
                            + " is a synthetic mechanics fixture; an actual new model review is required for this packet."
                        )
                    reviews[index] = ae.validate_review(fixture, fields, ids)
                    result["synthetic_leaf_replacements"] += 1
                continue
            # Exercise every formerly rejected structured result, selecting the earliest
            # only as input to a synthetic mechanics test; no historical verdict is replaced.
            candidates = []
            for events in sorted(
                (original / name).glob(f"packet-{index:04d}-attempt-*/events.jsonl")
            ):
                rows = [
                    json.loads(line) for line in events.read_text().splitlines() if line.strip()
                ]
                ends = [row for row in rows if row.get("type") == "result"]
                if len(ends) != 1 or ends[0].get("is_error") or ends[0].get("subtype") != "success":
                    continue
                value = ae.validate_review(ends[0]["structured_output"], fields, ids)
                candidates.append(value)
                result["validation_recovered_candidates"].append(
                    {
                        "path": str(events.relative_to(original)),
                        "sha256": ae.sha(events.read_bytes()),
                        "validator_accepts": True,
                    }
                )
            if not candidates:
                raise ValueError(f"No complete saved review for {name} packet {index}")
            reviews[index] = candidates[0]
        prefix = audit.render_prompt(
            (policy_root / "audit/prompts" / judge["prompt"]).read_text(),
            policy["facts"],
            common["agent_identity"],
        )
        observed = []

        def call(prompt, shape, validator, directory, seconds):
            observed.append(
                {
                    "request_chars": len(prompt) + len(syn.encoded(shape)),
                    "direct_children": shape["properties"]["reviewed_blocks"]["items"]["enum"],
                }
            )
            return validator(synthetic_review(shape))

        syn.synthesize(
            reviews,
            fields,
            prefix,
            common,
            output / name,
            time.monotonic() + 60,
            call,
            packet_count=len(coverage["packets"]),
        )
        graph = json.loads((output / name / "tree.json").read_text())
        assert graph["root"]["packets"] == list(range(1, len(coverage["packets"]) + 1))
        result["judges"][name] = {
            "leaf_packets": len(reviews),
            "synthetic_merge_calls": len(observed),
            "maximum_request_chars": max(row["request_chars"] for row in observed),
            "all_leaves_covered_once": True,
            "original_verdict_chars": sum(len(syn.encoded(r)) for r in reviews.values()),
        }
    result["original_audit_unchanged"] = before == tree_hashes(original)
    if not result["original_audit_unchanged"]:
        raise ValueError("Original audit changed during offline regression")
    result["adapter_regression_passed"] = True
    (output / "replay.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "original_audit_sha256"},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--simulate-invalid-leaves",
        action="store_true",
        help="Size-test rejected historical packets with synthetic fixtures; never certify them",
    )
    args = parser.parse_args()
    replay(args.trial, args.output, simulate_invalid_leaves=args.simulate_invalid_leaves)
