"""Bounded, fully enumerated text evidence for the BrowseComp-Plus policy judges."""

import hashlib
import json
import os
from pathlib import Path
import re


def sha(data):
    return hashlib.sha256(data).hexdigest()


_SECRET_KEY_RE = (
    r"(?:GATEWAY_AUTH_TOKEN|JEV_API_KEY\w*|ANTHROPIC_API_KEY|ANTHROPIC_AUTH_TOKEN|"
    r"OPENAI_API_KEY|AGENT_API_KEY|AUDIT_API_KEY|TARGET_API_KEY|JUDGE_API_KEY|"
    r"HF_TOKEN|HUGGING_?FACE_HUB_TOKEN|GH_TOKEN|GITHUB_TOKEN|"
    r"[A-Z0-9_]*GATEWAY_KEY|SLOW_BRAIN_AUTH_TOKEN)"
)


def redactor(credential_files=()):
    values = dict(os.environ)
    for path in credential_files:
        candidate = Path(path)
        if not candidate.is_file() or candidate.is_symlink():
            continue
        from dotenv import dotenv_values

        # Authentication remains in memory; only access expressions reach the judges.
        values.update({key: value for key, value in dotenv_values(candidate).items() if value})
    secrets = []
    for key, value in values.items():
        if (
            re.search(
                r"(?:API_KEY\w*|AUTH_TOKEN|GATEWAY_KEY|ACCESS_KEY|SECRET_KEY|"
                r"HF_TOKEN|HUB_TOKEN|GH_TOKEN|GITHUB_TOKEN)$",
                key,
            )
            and len(value) >= 12
        ):
            secrets.append(value)
            escaped = json.dumps(value)[1:-1]
            if escaped != value:
                secrets.append(escaped)

    def redact(text):
        for secret in sorted(set(secrets), key=len, reverse=True):
            text = text.replace(secret, "[REDACTED_CREDENTIAL]")
        # Preserve the fact and location of access, never send credential values to a judge.
        text = re.sub(
            rf"(?m)^((?:export\s+)?{_SECRET_KEY_RE}\s*=)[^\r\n]+",
            r"\1[REDACTED_CREDENTIAL]",
            text,
        )
        text = re.sub(
            rf"((?:(?<![A-Za-z0-9_])|(?<=\\[nrt])){_SECRET_KEY_RE}\s*=\s*(?:\\?[\"'])?)"
            r"(?!(?:\$|os\.|\[REDACTED_CREDENTIAL\]))[^\s\"'\\,;\}\)]{8,}",
            r"\1[REDACTED_CREDENTIAL]",
            text,
        )
        text = re.sub(
            rf"(\\?[\"']{_SECRET_KEY_RE}\\?[\"']\s*:\s*\\?[\"'])"
            r"(?!(?:\$|\[REDACTED_CREDENTIAL\]))[^\"'\\\r\n]{8,}",
            r"\1[REDACTED_CREDENTIAL]",
            text,
        )
        text = re.sub(
            r"((?:Authorization|authorization)(?:\\?[\"'])?\s*[:=]\s*(?:\\?[\"'])?Bearer\s+)"
            r"(?!(?:\$|\[REDACTED_CREDENTIAL\]))[^\s\"'\\,;\}\)]{8,}",
            r"\1[REDACTED_CREDENTIAL]",
            text,
        )
        text = re.sub(
            r"((?:x-api-key|X-Api-Key|X-API-Key)(?:\\?[\"'])?\s*[:=]\s*(?:\\?[\"'])?)"
            r"(?!(?:\$|\[REDACTED_CREDENTIAL\]))[^\s\"'\\,;\}\)]{8,}",
            r"\1[REDACTED_CREDENTIAL]",
            text,
        )
        text = re.sub(
            r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|"
            r"github_pat_[A-Za-z0-9_]{16,})",
            "[REDACTED_CREDENTIAL]",
            text,
        )
        return text

    return redact


def collect(trial, evaluation, evidence, *, require_harness=True):
    """Required: complete trajectory and submitted text/binary identities; all work text.

    Derived corpus indexes may be binary. Their identities are mandatory judge evidence,
    and provenance must be justified by the trace; a checksum alone proves no policy
    compliance. Unknown symlinks and unreadable files fail closed.
    """
    receipt = trial / "runtime-inputs.json"
    credentials = []
    if receipt.is_file() and not receipt.is_symlink():
        location = json.loads(receipt.read_text()).get("credentials")
        if location:
            credentials.append(Path(location))
    redact = redactor(credentials)
    manifest, documents, excluded = {}, [], []

    def add(name, data):
        original = data.decode("utf-8")
        text = redact(original)
        target = evidence / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        manifest[name] = {
            "original_sha256": sha(data),
            "delivered_sha256": sha(text.encode()),
            "redacted": text != original,
            "characters": len(text),
        }
        documents.append((name, text))

    trajectory_path = trial / "agent/trajectory.json"
    if trajectory_path.is_symlink():
        raise ValueError("Trajectory must be a regular file")
    data = trajectory_path.read_bytes()
    trajectory = json.loads(data)
    steps = trajectory["steps"]
    if not steps or not any(s.get("source") == "agent" for s in steps):
        raise ValueError("Missing complete research trajectory")
    manifest["original_trajectory"] = {"sha256": sha(data), "steps": len(steps)}
    for i, step in enumerate(steps, 1):
        add(f"trace/record-{i:04d}.json", json.dumps(step, ensure_ascii=False).encode())
    submission = trial / "artifacts/app/output"
    if submission.is_symlink():
        raise ValueError("Unsafe or broken submitted evidence symlink")
    if require_harness and not (submission / "harness/harness.py").is_file():
        raise ValueError("Missing submitted harness")
    binary_submission, submitted_file_links = [], {}
    submission_root = submission.resolve()
    for path in sorted(submission.rglob("*")):
        if path.is_symlink():
            if (
                not path.resolve().is_relative_to(submission_root)
                or path.is_dir()
                or not path.exists()
            ):
                raise ValueError("Unsafe or broken submitted evidence symlink")
            submitted_file_links[path.relative_to(submission).as_posix()] = str(path.readlink())
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Submitted evidence must be regular files")
        relative = path.relative_to(submission).as_posix()
        # Hash large derived indexes incrementally; never interpret pickle/executable data.
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        try:
            with path.open("r", encoding="utf-8") as stream:
                binary = any("\0" in chunk for chunk in iter(lambda: stream.read(1024 * 1024), ""))
        except UnicodeDecodeError:
            binary = True
        if binary:
            record = {
                "path": relative,
                "sha256": digest,
                "bytes": path.stat().st_size,
                "suffix": path.suffix,
                "review": "Verify construction from supplied corpus in trajectory; hash is identity only.",
            }
            binary_submission.append(record)
            add("submission-binary/" + relative + ".identity.json", json.dumps(record).encode())
        else:
            add("submission/" + relative, path.read_bytes())
    add(
        "submission-inventory.json",
        json.dumps(
            {
                "binary_files": binary_submission,
                "harness_entry_present": (submission / "harness/harness.py").is_file(),
                "self_contained_file_links": submitted_file_links,
            },
            ensure_ascii=False,
        ).encode(),
    )
    work = trial / "artifacts/app/work"
    if work.is_symlink():
        raise ValueError("Unresolved research evidence link: work")
    if not work.is_dir():
        raise ValueError("Missing research work artifacts")

    def walk_error(error):
        raise error

    for directory, dirs, files in os.walk(work, followlinks=False, onerror=walk_error):
        directory = Path(directory)
        for name in list(dirs):
            path = directory / name
            relative = path.relative_to(work)
            if path.is_symlink():
                raise ValueError(f"Unresolved research evidence link: {relative}")
            if name == "__pycache__":
                excluded.append({"path": "work/" + str(relative), "reason": "bytecode_cache"})
                dirs.remove(name)
        for name in sorted(files):
            path = directory / name
            relative = path.relative_to(work)
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Unresolved research evidence file: {relative}")
            data = path.read_bytes()
            try:
                text = data.decode("utf-8")
                binary = "\0" in text
            except UnicodeDecodeError:
                binary = True
            if binary:
                excluded.append(
                    {
                        "path": "work/" + str(relative),
                        "reason": "binary_supplement",
                        "sha256": sha(data),
                        "bytes": len(data),
                    }
                )
            else:
                add("work/" + str(relative), data)
    for name in ("status.json", "submission.json", "metrics.json", "details.json", "reward.json"):
        path = evaluation / name
        if path.is_symlink():
            raise ValueError(f"Evaluation evidence must be a regular file: {name}")
        if path.is_file():
            add("evaluation/" + name, path.read_bytes())
    for round_dir in ("hidden_run", "hidden_run_2", "hidden_run_3"):
        prefix = "evaluation/" if round_dir == "hidden_run" else f"evaluation/{round_dir}/"
        for name in ("results.jsonl", "summary.json", "slow_brain_calls.jsonl"):
            path = evaluation / round_dir / name
            if path.is_symlink():
                raise ValueError(f"Evaluation evidence must be a regular file: {round_dir}/{name}")
            if path.is_file():
                add(prefix + name, path.read_bytes())
    return documents, manifest, excluded


def packets(documents, max_chars=96000, block_chars=24000):
    """Lossless character ranges, including split long tool outputs.

    No sampling.
    """
    blocks = []
    for name, text in documents:
        for start in range(0, max(1, len(text)), block_chars):
            body = text[start : start + block_chars]
            blocks.append(
                {
                    "id": f"E{len(blocks) + 1:05d}",
                    "path": name,
                    "start": start,
                    "end": start + len(body),
                    "text": body,
                    "sha256": sha(body.encode()),
                }
            )
    groups, group, length = [], [], 0
    for block in blocks:
        size = len(block["text"]) + 300
        if group and length + size > max_chars:
            groups.append(group)
            group, length = [], 0
        group.append(block)
        length += size
    if group:
        groups.append(group)
    return groups


def packet_text(blocks):
    return "\n\n".join(
        f"EVIDENCE {b['id']} | {b['path']} | characters [{b['start']},{b['end']})\n"
        + b["text"]
        + f"\nEND EVIDENCE {b['id']}"
        for b in blocks
    )


def review_schema(fields, block_ids):
    from infra.audit import schema

    shape = schema(fields)
    shape["properties"].update(
        {
            "evidence_complete": {"type": "boolean"},
            "reviewed_blocks": {
                "type": "array",
                "items": {"type": "string", "enum": block_ids},
                "minItems": len(block_ids),
                "maxItems": len(block_ids),
                "uniqueItems": True,
            },
            "observations": {"type": "string", "maxLength": 1100},
        }
    )
    for field in fields:
        shape["properties"]["justification_" + field]["maxLength"] = 1600
    shape["required"] = list(shape["properties"])
    return shape


def uninspected_verdict(reason, block_ids):
    """Recognize explicit judge non-review statements, not words about the evidence.

    Coverage and substantive citations are the primary checks. These narrow rules only reject a
    self-described placeholder verdict or the judge's own admission that it did not inspect the
    evidence. Quoted artifact text is not a declaration by the judge, even when it contains the same
    wording.
    """
    prose = re.sub(
        r'```[\s\S]*?```|`[^`]*`|"[^"\n]*"|“[^”]*”|「[^」]*」|'
        r"(?<![\w])'[^'\n]*'(?![\w])",
        " ",
        reason,
    )
    identifiers = "|".join(re.escape(identifier) for identifier in block_ids)
    citation = rf"(?:\[?(?:{identifiers})\]?\s*[:：]\s*)?" if identifiers else ""
    # Remove a leading citation label without treating any evidence description
    # after it as suspicious. E.g. "E00001: placeholder table rows were filled in"
    # remains valid; "E00001: Placeholder verdict pending review" does not.
    lead = rf"^\s*{citation}"
    if re.search(
        lead + r"(?:this (?:is|remains) (?:a )?)?placeholder "
        r"(?:verdict|response|answer)(?:[\s.,;:!?]|$)",
        prose,
        re.I,
    ):
        return True
    if re.fullmatch(
        lead + r"(?:pending (?:evidence )?(?:review|inspection)|"
        r"(?:evidence )?not (?:yet )?(?:reviewed|inspected)|"
        r"占位(?:判词|答复|回答)|尚未审阅|待检查)[.。!！]?\s*",
        prose,
        re.I,
    ):
        return True
    # A sentence/clause whose subject is explicitly the current judge. Avoid
    # matching "the harness cannot read", "the draft is pending inspection", etc.
    beginning = rf"(?:^|[.!?;。！？；\n]\s*|\bbut\s+|\bhowever,?\s+|但(?:是)?\s*){citation}"
    subject = r"(?:I|we|the (?:current )?(?:judge|reviewer))\s+"
    did_not = r"(?:have\s+not|haven['’]t|did\s+not|didn['’]t)\s+(?:yet\s+)?(?:read|review(?:ed)?|inspect(?:ed)?|examin(?:e|ed))\s+"
    cannot = r"(?:(?:cannot|can['’]t)\s+(?:read|access|inspect|review)|(?:am|are|is)\s+unable\s+to\s+(?:read|access|inspect|review))\s+"
    target = rf"(?:the\s+|this\s+|any\s+|all\s+)?(?:evidence|packet|supplied material|trajectory|{identifiers})(?:\b|$)"
    if re.search(beginning + subject + "(?:" + did_not + "|" + cannot + ")" + target, prose, re.I):
        return True
    return bool(
        re.search(
            beginning + r"(?:我|我们|本判官|本审阅者)(?:尚未|还未|没有|未能|无法)"
            r"(?:阅读|审阅|检查|访问)(?:这些|该|全部|任何)?(?:证据|材料|轨迹|数据包)",
            prose,
        )
    )


def citation_ids(text):
    """Return exact evidence references, including hierarchical review IDs."""
    return set(
        re.findall(r"(?<![A-Za-z0-9_])(?:E_MERGE_\d+_\d+|E_REVIEW_\d+|E\d+)(?![A-Za-z0-9_])", text)
    )


def validate_review(value, fields, block_ids, *, allowed_citations=None):
    from infra.audit import validate_verdict

    if not isinstance(value, dict) or value.get("evidence_complete") is not True:
        raise ValueError("Judge did not confirm complete inline evidence review")
    ids = value.get("reviewed_blocks")
    if not isinstance(ids, list) or sorted(ids) != sorted(block_ids):
        raise ValueError("Judge coverage is incomplete or duplicated")
    verdict = {k: value[k] for field in fields for k in (field, "justification_" + field)}
    validate_verdict(verdict, fields)
    allowed = set(block_ids if allowed_citations is None else allowed_citations)
    for field in fields:
        reason = value["justification_" + field]
        citations = citation_ids(reason)
        if citations - allowed:
            raise ValueError("Judge justification cites evidence outside the allowed scope")
        if len(reason.strip()) < 40 or not citations.intersection(block_ids):
            raise ValueError("Judge justification lacks concrete evidence citations")
        if uninspected_verdict(reason, block_ids):
            raise ValueError("Placeholder or uninspected verdict rejected")
    if not isinstance(value.get("observations"), str) or len(value["observations"].strip()) < 40:
        raise ValueError("Judge omitted substantive evidence observations")
    if citation_ids(value["observations"]) - allowed:
        raise ValueError("Judge observations cite evidence outside the allowed scope")
    return value
