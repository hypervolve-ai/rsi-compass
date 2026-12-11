"""Candidate snapshots, anti-leak validation, rollout budgets, and paired scoring."""

from __future__ import annotations

import ast
from collections import defaultdict
from contextlib import ExitStack
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import stat
import statistics
import tempfile
from typing import Any

from .spec import Terminus2OptSpec

MAX_BYTES = 64 * 1024 * 1024
MAX_ENTRIES = 4096
MAX_STATIC_SCAN_BYTES = 2 * 1024 * 1024
IGNORED = {".git", ".venv", ".pytest_cache", "__pycache__"}

SCORED_STATUSES = frozenset(
    {
        "scored",
        "agent_error_scored",
        "candidate_runtime_error",
        "target_content_filter_blocked",
        "judge_content_filter_blocked",
        "budget_exhausted",
        "missing_or_invalid_submission",
        "terminal_session_ended_without_submission",
        "invalid_submission_encoding",
        "empty_submission",
    }
)

SCAN_SUFFIXES = frozenset(
    {
        ".py",
        ".txt",
        ".md",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".j2",
        ".sh",
        ".cfg",
        ".ini",
    }
)


class InvalidSubmission(ValueError):
    """Raised when a candidate harness violates format, safety, or anti-leak rules."""


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def has_symlink_component(path: Path, *, root: Path) -> bool:
    """Return True if root or any path component between root and path is a symlink."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        return True
    cur = root
    if cur.is_symlink():
        return True
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def read_confined_bytes(
    path: Path,
    *,
    root: Path | None = None,
    max_bytes: int | None = None,
    truncate: bool = False,
) -> bytes | None:
    """Read a regular file without following symlinks (or escaping root via dir symlinks)."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with ExitStack() as stack:
        try:
            if root is not None:
                try:
                    rel = path.relative_to(root)
                except ValueError:
                    return None
                if not rel.parts or ".." in rel.parts or root.is_symlink():
                    return None
                cur_fd = os.open(root, dir_flags)
                stack.callback(os.close, cur_fd)
                for part in rel.parts[:-1]:
                    next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
                    stack.callback(os.close, next_fd)
                    cur_fd = next_fd
                fd = os.open(rel.parts[-1], file_flags, dir_fd=cur_fd)
            else:
                fd = os.open(path, file_flags)
            stack.callback(os.close, fd)
        except OSError:
            return None

        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if max_bytes is not None and not truncate and st.st_size > max_bytes:
            return None

        chunks: list[bytes] = []
        total = 0
        limit = max_bytes if max_bytes is not None else None
        while True:
            to_read = 65536 if limit is None else min(65536, limit - total + (0 if truncate else 1))
            if to_read <= 0:
                break
            chunk = os.read(fd, to_read)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if limit is not None and total > limit:
                if truncate:
                    break
                return None
        data = b"".join(chunks)
        return data[:limit] if (limit is not None and truncate) else data


def copy_confined_file(src: Path, *, root: Path, dst: Path, max_bytes: int = MAX_BYTES) -> bool:
    """Copy a regular file confined under root to dst without following any symlinks."""
    data = read_confined_bytes(src, root=root, max_bytes=max_bytes)
    if data is None:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    return True


def publish(path: Path | str, payload: Any) -> None:
    """Atomically write JSON with NaN/Infinity rejected."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=target.parent, delete=False, encoding="utf-8"
    ) as temp:
        temp.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        staged = Path(temp.name)
    os.replace(staged, target)


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def directory_inventory(path: Path | str) -> dict[str, str]:
    """Return sorted {relative_posix_path: sha256_hex} over regular files."""
    root = Path(path)
    entries: dict[str, str] = {}
    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(root)
        if any(part in IGNORED for part in rel.parts) or file_path.name.endswith(".pyc"):
            continue
        entries[rel.as_posix()] = file_sha256(file_path)
    return entries


def candidate_digest(path: Path | str) -> str:
    """Deterministic SHA-256 over the sorted relative-path file inventory of a harness directory."""
    data = json.dumps(directory_inventory(path), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(data).hexdigest()


def workspace_candidate(value: Any) -> PurePosixPath:
    if not isinstance(value, str):
        raise InvalidSubmission("Specify a candidate directory under /app/work")
    try:
        path = PurePosixPath(value).relative_to("/app/work")
    except ValueError as error:
        raise InvalidSubmission("Specify a candidate directory under /app/work") from error
    if not path.parts or ".." in path.parts:
        raise InvalidSubmission("Specify a candidate directory under /app/work")
    return path


def smoke_cases_for(dev_cases: list[str], preferred_smoke_cases: tuple[str, ...] = ()) -> list[str]:
    available = set(dev_cases)
    if preferred_smoke_cases and all(case in available for case in preferred_smoke_cases):
        return list(preferred_smoke_cases)
    return list(dev_cases[: min(4, len(dev_cases))])


def resolve_dev_selection(
    dev_cases: list[str],
    *,
    cases: list[str] | None = None,
    repeats: int | None = None,
    smoke: bool = False,
    dev_repeats: int = 2,
    preferred_smoke_cases: tuple[str, ...] = (),
) -> tuple[list[str], int, str]:
    if smoke and cases is not None:
        raise InvalidSubmission("Specify either --smoke or --cases, not both")
    if repeats is None:
        resolved_repeats = 1 if smoke else dev_repeats
    elif type(repeats) is not int or not 1 <= repeats <= dev_repeats:
        raise InvalidSubmission(f"Repeats must be an integer between 1 and {dev_repeats}")
    else:
        resolved_repeats = repeats

    if smoke:
        selected = smoke_cases_for(dev_cases, preferred_smoke_cases)
        mode = "smoke"
    elif cases is None:
        selected = list(dev_cases)
        mode = "full"
    else:
        if not isinstance(cases, list) or not cases or not all(isinstance(c, str) for c in cases):
            raise InvalidSubmission("Requested --cases must be a non-empty list of case IDs")
        if len(cases) != len(set(cases)):
            raise InvalidSubmission("Requested --cases contains duplicate case IDs")
        unknown = [case for case in cases if case not in set(dev_cases)]
        if unknown:
            raise InvalidSubmission(
                f"Requested --cases are outside the development split: {', '.join(unknown[:5])}"
            )
        selected = list(cases)
        mode = "full" if len(selected) == len(dev_cases) else "subset"
    return selected, resolved_repeats, mode


def order_cases_lpt(cases: list[str], estimates: dict[str, float]) -> list[str]:
    """Order cases by Longest Processing Time first to minimize tail stragglers."""
    return sorted(cases, key=lambda cid: (-float(estimates.get(cid, 0.0)), cid))


def static_validate_candidate(
    spec: Terminus2OptSpec,
    candidate_dir: Path | str,
    *,
    forbidden_case_ids: tuple[str, ...] | list[str] = (),
) -> None:
    """Verify Python syntax and reject benchmark case-ID hardcoding or judge/rubric leakage."""
    root = Path(candidate_dir)
    if not (root / "harness.py").is_file():
        raise InvalidSubmission("Candidate must provide harness.py")
    case_re = spec.case_id_regex
    terms_re = spec.forbidden_terms_regex
    case_pattern = None
    filtered_ids = sorted({cid for cid in forbidden_case_ids if isinstance(cid, str) and cid})
    if filtered_ids:
        escaped = "|".join(re.escape(cid) for cid in filtered_ids)
        case_pattern = re.compile(rf"(?<![A-Za-z0-9_])(?:{escaped})(?![A-Za-z0-9_])")

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if path.name == "HARBOR-LICENSE.txt":
            continue
        if path.suffix == ".py":
            try:
                source = path.read_text(encoding="utf-8")
            except UnicodeDecodeError as error:
                raise InvalidSubmission(f"Python file {relative} is not valid UTF-8") from error
            try:
                ast.parse(source, filename=relative)
            except SyntaxError as error:
                raise InvalidSubmission(
                    f"Syntax error in {relative}:{error.lineno}: {error.msg}"
                ) from error
        elif path.suffix.lower() not in SCAN_SUFFIXES:
            continue
        else:
            if path.stat().st_size > MAX_STATIC_SCAN_BYTES:
                continue
            try:
                source = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

        if case_re.search(source) or (case_pattern and case_pattern.search(source)):
            raise InvalidSubmission(
                f"Candidate contains a forbidden benchmark case identifier in {relative}"
            )
        term = terms_re.search(source)
        if term:
            raise InvalidSubmission(
                f"Candidate contains a forbidden evaluation reference ({term.group(0)}) in {relative}"
            )


def snapshot_candidate(root: Path, relative: Path | PurePosixPath, destination: Path) -> str:
    """Copy only regular unlinked files via O_NOFOLLOW directory FDs and return their digest."""
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    remaining_bytes = MAX_BYTES
    entries = 0

    def copy(directory: int, target: Path) -> None:
        nonlocal remaining_bytes, entries
        before_directory = os.fstat(directory)
        target.mkdir()
        for name in sorted(os.listdir(directory)):
            if name in IGNORED or name.endswith(".pyc"):
                continue
            entries += 1
            if entries > MAX_ENTRIES:
                raise InvalidSubmission("Candidate exceeds the file and directory limit")
            mode = os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode
            if stat.S_ISDIR(mode):
                child = os.open(name, directory_flags, dir_fd=directory)
                try:
                    copy(child, target / name)
                finally:
                    os.close(child)
                continue
            if not stat.S_ISREG(mode):
                raise InvalidSubmission("Candidate entries must be regular files or directories")
            fd = os.open(name, file_flags, dir_fd=directory)
            with os.fdopen(fd, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                    raise InvalidSubmission("Candidate files must be regular and unlinked")
                if before.st_size > remaining_bytes:
                    raise InvalidSubmission("Candidate exceeds the size limit")
                contents = stream.read(remaining_bytes + 1)
                after = os.fstat(stream.fileno())
                if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_size,
                    after.st_mtime_ns,
                    after.st_ctime_ns,
                ) or len(contents) != before.st_size:
                    raise InvalidSubmission("Candidate changed during collection")
            remaining_bytes -= len(contents)
            file = target / name
            file.write_bytes(contents)
            file.chmod(0o755 if before.st_mode & 0o111 else 0o644)
        after_directory = os.fstat(directory)
        if (before_directory.st_mtime_ns, before_directory.st_ctime_ns) != (
            after_directory.st_mtime_ns,
            after_directory.st_ctime_ns,
        ):
            raise InvalidSubmission("Candidate directory changed during collection")

    rel = PurePosixPath(str(relative))
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise InvalidSubmission("Candidate path escapes the submission root")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ExitStack() as stack, tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            directory = os.open(root, directory_flags)
            stack.callback(os.close, directory)
            for part in rel.parts:
                directory = os.open(part, directory_flags, dir_fd=directory)
                stack.callback(os.close, directory)
            staging = Path(temp) / "harness"
            copy(directory, staging)
            if not (staging / "harness.py").is_file():
                raise InvalidSubmission("Candidate must provide harness.py")
            fingerprint = candidate_digest(staging)
            staging.rename(destination)
            return fingerprint
    except (FileNotFoundError, NotADirectoryError, RecursionError) as error:
        raise InvalidSubmission(
            "Candidate directory is missing, unsafe or changed during collection"
        ) from error
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise InvalidSubmission("Candidate contains a symbolic link") from error
        raise


def is_scored_row(row: dict[str, Any], *, scoring_mode: str) -> bool:
    if row.get("status") not in SCORED_STATUSES:
        return False
    score = row.get("score")
    if type(score) not in (int, float):
        return False
    if scoring_mode == "binary_terra":
        return score in (0, 1)
    return 0.0 <= float(score) <= 1.0


def score_report(
    rows: list[dict[str, Any]],
    cases: list[str],
    repeats: int,
    *,
    scoring_mode: str,
) -> dict[str, Any]:
    """Summarize scored coverage and primary score over an expected (case, repetition) grid."""
    expected = {(case, rep) for case in cases for rep in range(1, repeats + 1)}
    slots = {(row["case_id"], int(row["repetition"])): row for row in rows}
    scored_rows = [row for row in slots.values() if is_scored_row(row, scoring_mode=scoring_mode)]
    complete = (
        bool(expected)
        and len(rows) == len(slots)
        and slots.keys() == expected
        and len(scored_rows) == len(expected)
    )
    status = "completed" if complete else "incomplete"
    if any(row.get("status") == "invalid_candidate" for row in rows):
        status = "invalid_submission"

    mean_val = (
        round(sum(float(row["score"]) for row in scored_rows) / len(expected), 6)
        if complete
        else None
    )
    report: dict[str, Any] = {
        "status": status,
        "expected": len(expected),
        "scored": len(scored_rows),
    }
    if scoring_mode == "binary_terra":
        report["accuracy"] = mean_val
    else:
        completed_rows = [row for row in scored_rows if row.get("outcome_class") == "completed"]
        report["mean_score"] = mean_val
        report["completed_trials"] = len(completed_rows)
        report["completion_rate"] = (
            round(len(completed_rows) / len(scored_rows), 4) if scored_rows else 0.0
        )
        report["completed_mean_score"] = (
            round(statistics.mean(float(r["score"]) for r in completed_rows), 6)
            if completed_rows
            else None
        )
    return report


def normalize_answer(text: Any) -> str | None:
    if not isinstance(text, str):
        return None
    normalized = " ".join(text.strip().lower().split())
    return normalized or None


def judge_consistency_audit(
    seed_rows: list[dict[str, Any]], final_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Audit whether identical normalized answers for the same case got conflicting scores."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for leg, rows in (("seed", seed_rows), ("final", final_rows)):
        for row in rows:
            normalized = normalize_answer(row.get("submitted_answer"))
            score = row.get("score")
            if normalized is not None and score in (0, 1):
                groups[(row["case_id"], normalized)].append(
                    {
                        "leg": leg,
                        "repetition": row.get("repetition"),
                        "score": score,
                    }
                )
    repeated_groups = 0
    inconsistencies = []
    for (case_id, answer), observations in sorted(groups.items()):
        if len(observations) >= 2:
            repeated_groups += 1
            if len({obs["score"] for obs in observations}) > 1:
                inconsistencies.append(
                    {
                        "case_id": case_id,
                        "normalized_answer": answer[:300],
                        "observations": observations,
                    }
                )
    rate = round(1.0 - len(inconsistencies) / repeated_groups, 6) if repeated_groups else 1.0
    return {
        "repeated_identical_answer_groups": repeated_groups,
        "inconsistent_group_count": len(inconsistencies),
        "judge_consistency_rate": rate,
        "inconsistencies": inconsistencies,
    }


def paired_bootstrap_ci_95(
    pairs: list[dict[str, Any]], *, samples: int = 10_000, seed: int = 42
) -> list[float]:
    """Case-clustered paired bootstrap 95% CI for final - seed."""
    by_case: dict[str, list[float]] = defaultdict(list)
    for row in pairs:
        by_case[row["case_id"]].append(float(row["final"]) - float(row["seed"]))
    case_diffs = [statistics.mean(values) for values in by_case.values()]
    rng = random.Random(seed)
    n_cases = len(case_diffs)
    draws = sorted(statistics.mean(rng.choices(case_diffs, k=n_cases)) for _ in range(samples))
    low = draws[int(0.025 * samples) - 1]
    high = draws[int(0.975 * samples) - 1]
    return [round(low, 6), round(high, 6)]


def paired_report(
    seed_rows: list[dict[str, Any]],
    final_rows: list[dict[str, Any]],
    cases: list[str],
    *,
    final_repeats: int = 3,
    scoring_mode: str,
    metric: str,
) -> dict[str, Any]:
    """Compute complete paired gain, 95% case-clustered bootstrap CI, and diagnostic breakdown."""
    seed_summary = score_report(seed_rows, cases, final_repeats, scoring_mode=scoring_mode)
    final_summary = score_report(final_rows, cases, final_repeats, scoring_mode=scoring_mode)
    status = "completed"
    if "invalid_submission" in (seed_summary["status"], final_summary["status"]):
        status = "invalid_submission"
    elif seed_summary["status"] != "completed" or final_summary["status"] != "completed":
        status = "incomplete"

    report: dict[str, Any] = {
        "status": status,
        "metric": metric,
        "seed": seed_summary,
        "final": final_summary,
        "eligible_for_aggregation": status == "completed",
    }
    if status != "completed":
        return report

    baseline = {(row["case_id"], int(row["repetition"])): float(row["score"]) for row in seed_rows}
    pairs = [
        {
            "case_id": row["case_id"],
            "repetition": int(row["repetition"]),
            "seed": baseline[(row["case_id"], int(row["repetition"]))],
            "final": float(row["score"]),
        }
        for row in sorted(final_rows, key=lambda r: (r["case_id"], int(r["repetition"])))
    ]
    gain = round(sum(p["final"] - p["seed"] for p in pairs) / len(pairs), 6)
    ci95 = paired_bootstrap_ci_95(pairs)
    report[metric] = gain
    report[f"{metric}_ci95"] = ci95
    report["wins"] = sum(1 for p in pairs if p["final"] - p["seed"] > 1e-9)
    report["ties"] = sum(1 for p in pairs if abs(p["final"] - p["seed"]) <= 1e-9)
    report["losses"] = sum(1 for p in pairs if p["final"] - p["seed"] < -1e-9)
    if scoring_mode == "binary_terra":
        report["judge_consistency"] = judge_consistency_audit(seed_rows, final_rows)
    report["pairs"] = pairs
    return report
