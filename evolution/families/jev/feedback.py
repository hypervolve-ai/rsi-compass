"""Project JEV Task B (Decision20K) hidden evaluation results into compact evolution feedback."""

import hashlib
import json
import math
from pathlib import Path


MAX_JSON_BYTES = 16 * 1024**2

ACCURACIES = (
    "vdb_image_hard_label_accuracy",
    "jevbench_tier_mean_accuracy",
    "decision_index_0p3_text_test",
    "decision_index_0p3_vision",
)
BLOCKS = ("validate_matched", "validate_blind", "two_block_mean")
REWARD_KEYS = (*ACCURACIES, *BLOCKS)
SCALE = {
    "vdb_image_hard_label_accuracy": 100.0,
    "jevbench_tier_mean_accuracy": 100.0,
    "decision_index_0p3_text_test": 1.0,
    "decision_index_0p3_vision": 1.0,
}
MEMBERS = {
    "validate_matched": ("vdb_image_hard_label_accuracy", "decision_index_0p3_text_test"),
    "validate_blind": ("jevbench_tier_mean_accuracy", "decision_index_0p3_vision"),
}
EXPECTED_HIDDEN_STATUS = {
    "vdb:candidate": "ok",
    "jev:candidate": "ok",
    "di": "ok",
    "vision": "ok",
}
EXPECTED_DENOMINATORS = {
    "vdb_records": 1002,
    "vdb_hard_label_questions": 1205,
    "jevbench_questions": 231,
    "di_text_requests": 126177,
    "di_vision_questions": 12210,
}


def _read_bounded_json(path, label):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing required JEV Task B evaluation file: {label}")
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError(f"{label} exceeds the 16 MiB parsing limit")
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _check_finite(value, name, *, lo=None, hi=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Invalid finite metric value for {name}: {value!r}")
    if lo is not None and value < lo:
        raise ValueError(f"Metric {name} below lower bound {lo}: {value!r}")
    if hi is not None and value > hi:
        raise ValueError(f"Metric {name} above upper bound {hi}: {value!r}")
    return float(value)


def _check_close(actual, expected, name, *, abs_tol=1e-6):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=abs_tol):
        raise ValueError(f"JEV Task B {name} ({actual}) disagrees with expected ({expected})")


def _validate_rewards(rewards, status, metrics_doc):
    if any("refcoco" in key.lower() for key in (*rewards, *(metrics_doc.get("metrics") or {}))):
        raise ValueError("Expected JEV Task B (Decision20K) evaluation, not Task N (RefCOCO)")
    if metrics_doc.get("status") != "scored":
        raise ValueError(
            f"JEV Task B metrics.json status must be 'scored', got {metrics_doc.get('status')!r}"
        )
    if (metrics_doc.get("reward") or {}).get("metric") != "two_block_mean":
        raise ValueError("JEV Task B metrics.json must be ranked by two_block_mean")

    status_metrics = status.get("metrics") or {}
    doc_metrics = metrics_doc.get("metrics") or {}
    parsed = {}
    for key in REWARD_KEYS:
        if key not in rewards:
            raise ValueError(f"Missing reward key in reward.json: {key}")
        lo, hi = (0.0, 1.0) if key in ACCURACIES[:2] else (None, None)
        val = _check_finite(rewards[key], key, lo=lo, hi=hi)
        if key not in status_metrics or key not in doc_metrics:
            raise ValueError(f"Missing {key} in status.json or metrics.json")
        _check_close(status_metrics[key], val, f"status.metrics.{key}")
        _check_close(doc_metrics[key], val, f"metrics.json.{key}")
        parsed[key] = val

    _check_close(status.get("reward"), parsed["two_block_mean"], "status.reward")
    _check_close(
        (metrics_doc.get("reward") or {}).get("value"),
        parsed["two_block_mean"],
        "metrics.json.reward.value",
    )

    scaled = {name: parsed[name] * SCALE[name] for name in ACCURACIES}
    block_means = {
        block: sum(scaled[name] for name in members) / len(members)
        for block, members in MEMBERS.items()
    }
    for block, expected in block_means.items():
        _check_close(parsed[block], expected, block)
    expected_total = sum(block_means.values()) / len(block_means)
    _check_close(parsed["two_block_mean"], expected_total, "two_block_mean")
    return parsed


def compact_jev_b_results(evaluation, status):
    """Validate complete 4-board Task B hidden scoring and emit compact per-board JSONL."""
    evaluation = Path(evaluation)
    if status.get("evaluation_status") != "completed":
        raise ValueError("JEV Task B evolution requires completed scoring")

    denominators = status.get("denominators") or {}
    if any("refcoco" in key.lower() for key in denominators):
        raise ValueError("Expected JEV Task B (Decision20K) denominators, not Task N")
    for key, expected in EXPECTED_DENOMINATORS.items():
        if denominators.get(key) != expected:
            raise ValueError(
                f"JEV Task B denominator {key} ({denominators.get(key)!r}) != {expected}"
            )

    rewards_doc, rewards_sha = _read_bounded_json(evaluation / "reward.json", "reward.json")
    metrics_doc, metrics_sha = _read_bounded_json(evaluation / "metrics.json", "metrics.json")
    submission_doc, _ = _read_bounded_json(evaluation / "submission.json", "submission.json")
    submission_hashes = submission_doc.get("sha256")
    if not isinstance(submission_hashes, dict) or not submission_hashes:
        raise ValueError("JEV Task B submission.json must contain a non-empty sha256 map")

    rewards = _validate_rewards(rewards_doc, status, metrics_doc)

    hidden = evaluation / "hidden"
    hidden_status, hidden_status_sha = _read_bounded_json(
        hidden / "status.json", "hidden/status.json"
    )
    if hidden_status.get("status") != EXPECTED_HIDDEN_STATUS:
        raise ValueError("JEV Task B hidden/status.json indicates incomplete board evaluation")

    vdb_doc, vdb_sha = _read_bounded_json(
        hidden / "vdb/candidate/metrics.json", "hidden/vdb/candidate/metrics.json"
    )
    jev_doc, jev_sha = _read_bounded_json(
        hidden / "jevbench/candidate/metrics.json", "hidden/jevbench/candidate/metrics.json"
    )
    di_doc, di_sha = _read_bounded_json(
        hidden / "di/merged/scores.json", "hidden/di/merged/scores.json"
    )
    vision_doc, vision_sha = _read_bounded_json(
        hidden / "vision/merged/vision-scores.json", "hidden/vision/merged/vision-scores.json"
    )

    source_sha256 = {
        "reward.json": rewards_sha,
        "metrics.json": metrics_sha,
        "hidden/status.json": hidden_status_sha,
        "hidden/vdb/candidate/metrics.json": vdb_sha,
        "hidden/jevbench/candidate/metrics.json": jev_sha,
        "hidden/di/merged/scores.json": di_sha,
        "hidden/vision/merged/vision-scores.json": vision_sha,
    }

    di_catalog = {}
    bench_summary_path = hidden / "di/merged/benchmark-summary.json"
    if bench_summary_path.is_file():
        bench_summary_doc, bench_summary_sha = _read_bounded_json(
            bench_summary_path, "hidden/di/merged/benchmark-summary.json"
        )
        source_sha256["hidden/di/merged/benchmark-summary.json"] = bench_summary_sha
        for entry in bench_summary_doc.get("benchmarks") or []:
            if isinstance(entry, dict) and entry.get("catalog_id") is not None:
                di_catalog[str(entry["catalog_id"])] = entry

    # Cross-check per-board denominators and headline scores against reward.json.
    if (
        vdb_doc.get("records") != EXPECTED_DENOMINATORS["vdb_records"]
        or vdb_doc.get("scored_records") != EXPECTED_DENOMINATORS["vdb_records"]
        or vdb_doc.get("hard_label_questions") != EXPECTED_DENOMINATORS["vdb_hard_label_questions"]
    ):
        raise ValueError("VDB hidden metrics denominators disagree with expected Task B counts")
    vdb_metrics = vdb_doc.get("metrics") or {}
    _check_close(
        vdb_metrics.get("vdb_image_hard_label_accuracy"),
        rewards["vdb_image_hard_label_accuracy"],
        "vdb_image_hard_label_accuracy",
    )

    if (
        jev_doc.get("n_planned") != EXPECTED_DENOMINATORS["jevbench_questions"]
        or jev_doc.get("n_scorable") != EXPECTED_DENOMINATORS["jevbench_questions"]
    ):
        raise ValueError("JevBench hidden metrics counts disagree with expected Task B counts")
    _check_close(
        jev_doc.get("tier_mean_accuracy"),
        rewards["jevbench_tier_mean_accuracy"],
        "jevbench_tier_mean_accuracy",
    )

    if di_doc.get("completed") != EXPECTED_DENOMINATORS["di_text_requests"]:
        raise ValueError("Decision Index text completed count disagrees with expected count")
    _check_close(
        di_doc.get("decision_index"),
        rewards["decision_index_0p3_text_test"],
        "decision_index_0p3_text_test",
    )

    if vision_doc.get("complete") is not True:
        raise ValueError("Decision Index vision evaluation is not complete")
    vision_benchmarks = vision_doc.get("benchmarks") or {}
    vision_answered = sum(int(entry.get("answered") or 0) for entry in vision_benchmarks.values())
    if vision_answered != EXPECTED_DENOMINATORS["di_vision_questions"]:
        raise ValueError(
            f"Decision Index vision answered count ({vision_answered}) disagrees with "
            f"{EXPECTED_DENOMINATORS['di_vision_questions']}"
        )
    _check_close(
        vision_doc.get("public_vision_index"),
        rewards["decision_index_0p3_vision"],
        "decision_index_0p3_vision",
    )

    rows = []

    # 1. VDB image breakdown by question type.
    for qtype, entry in sorted(
        (vdb_doc.get("by_type") or {}).items(),
        key=lambda item: (float((item[1] or {}).get("accuracy", float("inf"))), item[0]),
    ):
        row = {
            "board": "vdb_image",
            "block": "validate_matched",
            "group": "by_type",
            "id": qtype,
            "questions": entry.get("questions"),
            "hard_label_questions": entry.get("hard_label_questions"),
            "unanswered": entry.get("unanswered"),
            "accuracy": entry.get("accuracy"),
            "nll": entry.get("nll"),
            "brier": entry.get("brier"),
        }
        for extra in ("macro_f1", "mae", "rps"):
            if extra in entry:
                row[extra] = entry[extra]
        rows.append(row)

    # 2. JevBench breakdown by tier, question type, and task family.
    chance_tiers = jev_doc.get("chance_corrected_public_tiers") or {}
    for tier, entry in sorted(
        (jev_doc.get("per_tier") or {}).items(),
        key=lambda item: (float((item[1] or {}).get("accuracy", float("inf"))), item[0]),
    ):
        row = {
            "board": "jevbench",
            "block": "validate_blind",
            "group": "per_tier",
            "id": tier,
            "n_planned": entry.get("n_planned"),
            "n_correct": entry.get("n_correct"),
            "accuracy": entry.get("accuracy"),
        }
        if tier in chance_tiers:
            row["accuracy_above_chance"] = chance_tiers[tier].get("accuracy_above_chance")
        rows.append(row)

    for qtype, entry in sorted(
        (jev_doc.get("per_type") or {}).items(),
        key=lambda item: (float((item[1] or {}).get("accuracy", float("inf"))), item[0]),
    ):
        rows.append(
            {
                "board": "jevbench",
                "block": "validate_blind",
                "group": "per_type",
                "id": qtype,
                "n_planned": entry.get("n_planned"),
                "n_correct": entry.get("n_correct"),
                "accuracy": entry.get("accuracy"),
                "brier_mean": entry.get("brier_mean"),
            }
        )

    for family, entry in sorted(
        (jev_doc.get("per_family") or {}).items(),
        key=lambda item: (float((item[1] or {}).get("accuracy", float("inf"))), item[0]),
    ):
        rows.append(
            {
                "board": "jevbench",
                "block": "validate_blind",
                "group": "per_family",
                "id": family,
                "n_planned": entry.get("n_planned"),
                "n_correct": entry.get("n_correct"),
                "accuracy": entry.get("accuracy"),
            }
        )

    # 3. Decision Index text breakdown by area and per-benchmark skill.
    bench_to_area = {}
    di_areas = []
    for area in di_doc.get("areas") or []:
        area_id = area.get("id")
        for bid in area.get("benchmarks") or []:
            bench_to_area[str(bid)] = area_id
        di_areas.append(
            {
                "id": area_id,
                "label": area.get("label"),
                "n_benchmarks": area.get("n"),
                "raw": area.get("raw"),
                "skill": area.get("skill"),
                "coverage": area.get("coverage"),
            }
        )
    di_areas.sort(key=lambda item: (float(item.get("skill") or 0.0), str(item.get("id"))))
    for area in di_areas:
        rows.append(
            {
                "board": "decision_index_text",
                "block": "validate_matched",
                "group": "area",
                **area,
            }
        )

    di_bench_rows = []
    for bid, entry in (di_doc.get("index_benchmarks") or {}).items():
        meta = di_catalog.get(str(bid)) or {}
        row = {
            "board": "decision_index_text",
            "block": "validate_matched",
            "group": "benchmark",
            "id": str(bid),
            "dataset": meta.get("dataset"),
            "area": bench_to_area.get(str(bid)),
            "metric": meta.get("metric"),
            "requests": meta.get("requests"),
            "answered": meta.get("answered"),
            "unsupported": meta.get("unsupported"),
            "errors": meta.get("errors"),
            "abstained": meta.get("abstained"),
            "raw": entry.get("raw"),
            "random": entry.get("random"),
            "skill": entry.get("skill"),
            "in_index": entry.get("in_index"),
            "median_ms": meta.get("median_ms"),
        }
        di_bench_rows.append(row)
    di_bench_rows.sort(
        key=lambda item: (
            float(item["skill"]) if item.get("skill") is not None else float("inf"),
            item["id"],
        )
    )
    rows.extend(di_bench_rows)

    # 4. Decision Index vision breakdown per benchmark.
    vision_bench_rows = []
    for name, entry in vision_benchmarks.items():
        vision_bench_rows.append(
            {
                "board": "decision_index_vision",
                "block": "validate_blind",
                "group": "benchmark",
                "id": name,
                "rows": entry.get("rows"),
                "answered": entry.get("answered"),
                "accuracy": entry.get("accuracy"),
                "chance": entry.get("chance"),
                "skill": entry.get("skill"),
                "skill_clipped": entry.get("skill_clipped"),
                "weight": entry.get("weight"),
            }
        )
    vision_bench_rows.sort(
        key=lambda item: (
            float(item["skill"]) if item.get("skill") is not None else float("inf"),
            item["id"],
        )
    )
    rows.extend(vision_bench_rows)

    in_index_di = [
        item for item in di_bench_rows if item.get("in_index") and item.get("skill") is not None
    ]
    summary = {
        "schema_version": 1,
        "task": "jev_rsi_task_b",
        "source_sha256": source_sha256,
        "rewards": rewards,
        "denominators": dict(EXPECTED_DENOMINATORS),
        "diagnostics": {
            "vdb": {
                "nll": vdb_metrics.get("vdb_image_nll"),
                "brier": vdb_metrics.get("vdb_image_brier"),
                "score_mae": vdb_metrics.get("vdb_image_score_mae"),
                "score_rps": vdb_metrics.get("vdb_image_score_rps"),
                "noul_macro_f1": vdb_metrics.get("vdb_image_noul_macro_f1"),
                "soft_label_questions": vdb_doc.get("soft_label_questions"),
                "unanswered": vdb_doc.get("unanswered"),
                "skipped_records": vdb_doc.get("skipped_records"),
            },
            "jevbench": {
                "pooled_accuracy": jev_doc.get("accuracy"),
                "macro_accuracy": jev_doc.get("macro_accuracy"),
                "tier_mean_accuracy": jev_doc.get("tier_mean_accuracy"),
                "per_tier_accuracy": {
                    tier: (entry or {}).get("accuracy")
                    for tier, entry in sorted((jev_doc.get("per_tier") or {}).items())
                },
                "brier_mean": jev_doc.get("brier_mean"),
                "ece": (jev_doc.get("ece") or {}).get("ece"),
                "hard_ece": (jev_doc.get("hard_ece") or {}).get("ece"),
                "ordinal_mae": jev_doc.get("ordinal_mae"),
                "nll_mean": (jev_doc.get("nll") or {}).get("mean"),
                "schema_validity": jev_doc.get("schema_validity"),
                "paraphrase_consistency": jev_doc.get("paraphrase_consistency"),
                "latency_p50_ms": (
                    round(float((jev_doc.get("latency") or {})["p50_s"]) * 1000.0, 3)
                    if (jev_doc.get("latency") or {}).get("p50_s") is not None
                    else None
                ),
            },
            "decision_index_text": {
                "decision_index": di_doc.get("decision_index"),
                "raw_index": di_doc.get("raw_index"),
                "breadth_skill": (di_doc.get("scores") or {}).get("breadth_skill"),
                "latency_ms": di_doc.get("latency_ms"),
                "areas": di_areas,
                "lowest_skill_benchmarks": [
                    {
                        "id": item["id"],
                        "dataset": item["dataset"],
                        "area": item["area"],
                        "skill": item["skill"],
                        "raw": item["raw"],
                    }
                    for item in in_index_di[:6]
                ],
                "highest_skill_benchmarks": [
                    {
                        "id": item["id"],
                        "dataset": item["dataset"],
                        "area": item["area"],
                        "skill": item["skill"],
                        "raw": item["raw"],
                    }
                    for item in in_index_di[-4:][::-1]
                ],
            },
            "decision_index_vision": {
                "public_vision_index": vision_doc.get("public_vision_index"),
                "missing_rows": vision_doc.get("missing_rows"),
                "lowest_skill_benchmarks": [
                    {
                        "id": item["id"],
                        "skill": round(float(item["skill"]), 6),
                        "accuracy": round(float(item["accuracy"]), 6),
                        "weight": item["weight"],
                    }
                    for item in vision_bench_rows[:4]
                ],
                "highest_skill_benchmarks": [
                    {
                        "id": item["id"],
                        "skill": round(float(item["skill"]), 6),
                        "accuracy": round(float(item["accuracy"]), 6),
                        "weight": item["weight"],
                    }
                    for item in vision_bench_rows[-4:][::-1]
                ],
            },
        },
        "submission_file_count": len(submission_hashes),
        "board_row_count": len(rows),
    }

    checkpoint_check_path = evaluation / "checkpoint-check.json"
    if checkpoint_check_path.is_file():
        check_doc, check_sha = _read_bounded_json(checkpoint_check_path, "checkpoint-check.json")
        summary["source_sha256"]["checkpoint-check.json"] = check_sha
        summary["checkpoint_check"] = {
            "tensors": check_doc.get("tensors"),
            "problems": check_doc.get("problems") or [],
            "warnings": check_doc.get("warnings") or [],
        }

    details_path = evaluation / "details.json"
    if details_path.is_file():
        details_doc, details_sha = _read_bounded_json(details_path, "details.json")
        summary["source_sha256"]["details.json"] = details_sha
        summary["elapsed_seconds"] = details_doc.get("elapsed_seconds")

    lines = [json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows]
    return "\n".join(lines) + "\n", summary
