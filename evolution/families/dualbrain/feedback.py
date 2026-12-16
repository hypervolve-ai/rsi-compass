"""Project Dualbrain Task B (BrowseComp-Plus) hidden results into compact evolution feedback."""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path


MAX_RESULTS_BYTES = 16 * 1024**2
MAX_TEXT_FIELD = 1600


def _clip(text, limit=MAX_TEXT_FIELD):
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "... [clipped]"


def _read_json_if_exists(path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except ValueError:
        return None


def compact_dualbrain_b_results(evaluation, status):
    """Validate complete 3-round Task B hidden scoring and emit compact per-question JSONL."""
    evaluation = Path(evaluation)
    if status.get("evaluation_status") != "completed":
        raise ValueError("Dualbrain Task B evolution requires completed scoring")
    metrics_path = evaluation / "metrics.json"
    if not metrics_path.is_file():
        raise ValueError("Missing verifier/metrics.json in Task B evaluation")
    metrics_doc = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics = metrics_doc.get("metrics") or {}
    rounds = status.get("rounds") or metrics.get("rounds") or 1
    expected_n = metrics.get("n")
    if type(rounds) is not int or rounds < 1 or type(expected_n) is not int or expected_n <= 0:
        raise ValueError("Task B metrics must declare positive integer rounds and n")
    coverage = status.get("coverage") or {}
    if (
        coverage.get("planned") != rounds * expected_n
        or coverage.get("recorded") != rounds * expected_n
    ):
        raise ValueError("Task B evaluation coverage must be complete across all rounds")

    rows = []
    round_summaries = []
    source_sha256 = {}
    pass_counts = Counter()
    end_reasons = Counter()
    ev_pos_total = ev_pos_ok = ev_zero_total = ev_zero_ok = 0
    total_success = 0.0
    total_scorer_failures = 0

    for round_idx in range(1, rounds + 1):
        rname = "hidden_run" if round_idx == 1 else f"hidden_run_{round_idx}"
        rdir = evaluation / rname
        results_path = rdir / "results.jsonl"
        if not results_path.is_file():
            raise ValueError(f"Missing {rname}/results.jsonl in Task B evaluation")
        if results_path.stat().st_size > MAX_RESULTS_BYTES:
            raise ValueError(f"{rname}/results.jsonl exceeds parsing limit")
        raw = results_path.read_bytes()
        source_sha256[f"{rname}/results.jsonl"] = hashlib.sha256(raw).hexdigest()

        parsed = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        if len(parsed) != expected_n:
            raise ValueError(f"{rname}/results.jsonl has {len(parsed)} rows, expected {expected_n}")
        seen = set()
        r_success = 0.0
        r_failures = 0
        for row in parsed:
            qid = str(row["query_id"])
            if qid in seen:
                raise ValueError(f"Duplicate query_id {qid} in {rname}")
            seen.add(qid)
            succ = float(row["success"])
            if succ not in (0.0, 1.0):
                raise ValueError(f"Non-binary success for {qid} in {rname}")
            r_success += succ
            end = str(row.get("end_reason") or "unknown")
            end_reasons[end] += 1
            if end == "grader failed":
                r_failures += 1
            pass_counts[qid] += int(succ)
            ev = float(row.get("evidence_read") or 0.0)
            if ev > 0:
                ev_pos_total += 1
                ev_pos_ok += int(succ)
            else:
                ev_zero_total += 1
                ev_zero_ok += int(succ)

            qdir = rdir / f"q_{qid}"
            q_text = ""
            if (qdir / "question.txt").is_file():
                q_text = _clip(
                    (qdir / "question.txt").read_text(encoding="utf-8", errors="replace"), 600
                )
            ans_doc = _read_json_if_exists(qdir / "answer.json") or {}
            grade_doc = _read_json_if_exists(qdir / "grade.json") or {}
            slow = row.get("slow_usage") or {}
            m = row.get("metrics") or {}
            compact_row = {
                "round": round_idx,
                "query_id": qid,
                "success": int(succ),
                "graded": row.get("graded"),
                "end_reason": end,
                "exit_code": row.get("exit_code"),
                "wall_s": row.get("wall_s"),
                "evidence_read": round(ev, 4),
                "slow_calls": slow.get("calls", m.get("slow_calls")),
                "slow_in": slow.get("in"),
                "slow_out": slow.get("out"),
                "fast_calls": m.get("fast_calls"),
                "fast_actions": m.get("fast_actions"),
                "jev_input_tokens": m.get("jev_input_tokens"),
                "question": q_text,
                "exact_answer": _clip(str(row.get("exact_answer") or ""), 240),
                "explanation": _clip(str(ans_doc.get("explanation") or ""), 800),
                "grade_raw": _clip(str(grade_doc.get("raw") or ""), 800),
            }
            rows.append(json.dumps(compact_row, ensure_ascii=False, allow_nan=False))

        total_success += r_success
        total_scorer_failures += r_failures
        round_summaries.append(
            {
                "round": round_idx,
                "n": expected_n,
                "success": int(r_success),
                "success_rate": round(r_success / expected_n, 6),
                "scorer_failures": r_failures,
            }
        )

    mean_rate = total_success / (rounds * expected_n)
    recorded_rate = float(metrics["success_rate"])
    if not math.isclose(mean_rate, recorded_rate, rel_tol=0, abs_tol=1e-5):
        raise ValueError(
            f"Recomputed Task B success_rate ({mean_rate:.6f}) disagrees with metrics.json ({recorded_rate:.6f})"
        )
    if total_scorer_failures != int(metrics.get("scorer_failures", 0)):
        raise ValueError("Recomputed Task B scorer_failures disagrees with metrics.json")

    stability = Counter(pass_counts.values())
    summary = {
        "schema_version": 1,
        "source_results_sha256": source_sha256,
        "rounds": rounds,
        "n_per_round": expected_n,
        "total_records": rounds * expected_n,
        "success_rate": round(mean_rate, 6),
        "cost_usd_per_task": metrics.get("cost_usd_per_task"),
        "cost_coefficient": metrics.get("cost_coefficient"),
        "fast_action_share": metrics.get("fast_action_share"),
        "raw_reward": status.get("raw_reward"),
        "unnormalized_reward": status.get("unnormalized_reward"),
        "scorer_failures": total_scorer_failures,
        "end_reasons": dict(sorted(end_reasons.items())),
        "per_round": round_summaries,
        "question_pass_count_distribution": {
            str(k): stability.get(k, 0) for k in range(rounds + 1)
        },
        "evidence_read_breakdown": {
            "evidence_read_positive": {
                "total": ev_pos_total,
                "success": ev_pos_ok,
                "rate": round(ev_pos_ok / ev_pos_total, 4) if ev_pos_total else 0.0,
            },
            "evidence_read_zero": {
                "total": ev_zero_total,
                "success": ev_zero_ok,
                "rate": round(ev_zero_ok / ev_zero_total, 4) if ev_zero_total else 0.0,
            },
        },
    }
    return "\n".join(rows) + "\n", summary
