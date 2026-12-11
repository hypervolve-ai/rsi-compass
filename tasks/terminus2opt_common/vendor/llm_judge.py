"""BiomniBench-DA LLM judge.

Kept from the upstream `02harbor/publish/*/tests/llm_judge.py`:

- the prompt, the task's `rubric.txt`, and its 0-100 rubric total;
- a zero, without a judge call, when the agent wrote neither output.

Changed (the benchmark's README has the details):

- the reward is Harbor's 0-1 `reward`, the rubric total / 100;
- the lenient JSON parser and rubric-level total (previously patched in by the
  evaluation harness at run time) are part of the grader;
- an unreadable rubric, invalid level, or missing/extra judged criterion is
  *unscored*: no reward file is written; judge-supplied numbers never replace
  the rubric mapping;
- the judge is configured through `JUDGE_*` variables and called once
  through LiteLLM, with retries disabled, so the grading job owns retries.

Reward convention: `reward.json` holds only `{"reward": <0-1>}`; details go
to `evaluation.json`, and request/response evidence to `judge_*.json`.
"""

import json
import os
import re
from pathlib import Path

VERIFIER_DIR = Path("/logs/verifier")
RUBRIC_PATH = Path("/tests/rubric.txt")
CRITERION_KEY = re.compile(r"criterion_\d+")
# `JUDGE_PROVIDER` values whose LiteLLM prefix differs; the rest are the same.
LITELLM_PROVIDERS = {"fireworks": "fireworks_ai"}


class Unscored(Exception):
    """The judgment cannot produce a valid score."""


def _write_json(name, value):
    VERIFIER_DIR.mkdir(parents=True, exist_ok=True)
    (VERIFIER_DIR / name).write_text(json.dumps(value, indent=2, default=str))


def _judge_settings():
    effort = os.environ.get("JUDGE_REASONING_EFFORT", "high").strip()
    temperature = os.environ.get("JUDGE_TEMPERATURE", "").strip()
    return {
        "provider": os.environ.get("JUDGE_PROVIDER", "openai").strip() or "openai",
        "model": os.environ.get("JUDGE_MODEL", "gpt-6.1-sol").strip(),
        "base_url": os.environ.get("JUDGE_BASE_URL", "").strip() or None,
        "reasoning_effort": effort or None,
        "temperature": float(temperature) if temperature else None,
        "max_output": int(os.environ.get("JUDGE_MAX_OUTPUT", "32768")),
        "request_timeout_s": float(os.environ.get("JUDGE_REQUEST_TIMEOUT_S", "600")),
    }


def _build_prompt(rubric, trace_content, answer_content):
    # Upstream prompt, unchanged.
    return f"""You are an expert evaluator for a data analysis task.

Evaluate the agent's work using the following rubric:

{rubric}

Here is the agent's analysis trace:

<trace>
{trace_content if trace_content else "[No trace file provided]"}
</trace>

Here is the agent's final answer:

<answer>
{answer_content if answer_content else "[No answer file provided]"}
</answer>

Evaluate the agent's work against each criterion in the rubric. For each criterion:
1. Determine which level (A, B, or C) best describes the agent's work
2. Assign the corresponding points
3. Provide a brief explanation

You MUST respond with a JSON object in this exact format. The total_score MUST equal the sum of all criterion scores.
{{
  "total_score": <sum of all criterion scores>,
  "criteria": {{
    "criterion_1": {{"score": <points>, "level": "<A/B/C>", "reason": "<brief explanation>"}},
    "criterion_2": {{"score": <points>, "level": "<A/B/C>", "reason": "<brief explanation>"}},
    ...
  }},
  "overall_reasoning": "<summary of evaluation>"
}}

Only output the JSON object, nothing else."""


def _call_judge(settings, prompt):
    import litellm

    provider = LITELLM_PROVIDERS.get(settings["provider"], settings["provider"])
    request = {
        "model": f"{provider}/{settings['model']}",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": settings["max_output"],
    }
    if settings["reasoning_effort"]:
        request["reasoning_effort"] = settings["reasoning_effort"]
    if settings["temperature"] is not None:
        request["temperature"] = settings["temperature"]
    _write_json("judge_request.json", request)
    response = litellm.completion(
        **request,
        api_key=os.environ.get("JUDGE_API_KEY") or None,
        api_base=settings["base_url"],
        timeout=settings["request_timeout_s"],
        num_retries=0,
        max_retries=0,
    )
    _write_json("judge_response.json", response.model_dump(mode="json"))
    choice = response.choices[0] if response.choices else None
    if choice is None or choice.finish_reason == "content_filter" or getattr(choice.message, "refusal", None):
        raise Unscored("judge refused the request or returned no choice")
    if not isinstance(choice.message.content, str):
        raise Unscored("judge response has no text content")
    return choice.message.content


def _loads_lenient_json(response_text):
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        json_str = _extract_json_object(response_text)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            return json.loads(_strip_trailing_commas(json_str))


def _extract_json_object(text):
    start_idx = text.find("{")
    if start_idx == -1:
        raise json.JSONDecodeError("No JSON object found", text, 0)
    brace_count = 0
    for index, char in enumerate(text[start_idx:], start_idx):
        if char == "{":
            brace_count += 1
        elif char == "}":
            brace_count -= 1
            if brace_count == 0:
                return text[start_idx : index + 1]
    raise json.JSONDecodeError("Unterminated JSON object", text, start_idx)


def _strip_trailing_commas(json_str):
    previous = None
    while previous != json_str:
        previous = json_str
        json_str = re.sub(r",\s*([}\]])", r"\1", json_str)
    return json_str


def _parse_rubric_levels(rubric_text):
    levels_by_criterion = {}
    parts = re.split(
        r"^[ \t]*(?:#{1,6}[ \t]+)?Criterion[ \t]+(\d+)[ \t]*:",
        rubric_text,
        flags=re.MULTILINE,
    )
    for index in range(1, len(parts), 2):
        name = f"criterion_{int(parts[index])}"
        if name in levels_by_criterion:
            raise Unscored(f"rubric repeats {name}")
        body = parts[index + 1]
        bracketed = re.findall(
            r"^[ \t]*(?:-[ \t]+)?(?:\[([A-Z])\]|([A-Z]))\s*\(\s*(-?\d+)(?:[ \t]*[-–][ \t]*(-?\d+))?(?:\s+points?)?\s*\)",
            body,
            re.MULTILINE,
        )
        matches = [(bracket or bare, low, high or low) for bracket, bare, low, high in bracketed]
        compact = re.search(r"Levels:\s*((?:[A-Z]\s*=\s*-?\d+\s*)+)", body)
        if compact:
            matches.extend(
                (level, value, value)
                for level, value in re.findall(r"([A-Z])\s*=\s*(-?\d+)", compact.group(1))
            )
        levels: dict[str, tuple[int, int]] = {}
        for level, low, high in matches:
            points = (int(low), int(high))
            if points[0] > points[1]:
                raise Unscored(f"rubric has a reversed point range for {name} level {level}")
            if level in levels and levels[level] != points:
                raise Unscored(f"rubric has conflicting points for {name} level {level}")
            levels[level] = points
        if not levels:
            raise Unscored(f"rubric has no readable level points for {name}")
        levels_by_criterion[name] = levels
    expected = {f"criterion_{number}" for number in range(1, len(levels_by_criterion) + 1)}
    if not expected or set(levels_by_criterion) != expected:
        raise Unscored("rubric must have consecutive criteria starting at 1")
    declared = re.search(r"Criteria\s*\((\d+)\)", rubric_text, re.IGNORECASE)
    if declared and int(declared.group(1)) != len(expected):
        raise Unscored("rubric criterion count does not match its headings")
    return levels_by_criterion


def _criterion_points(name, criterion, allowed):
    """Only the rubric's points for a valid selected level determine the score."""
    if not isinstance(criterion, dict):
        raise Unscored(f"judge reply's {name} is not an object")
    level = str(criterion.get("level") or "").strip().upper()
    if level not in allowed:
        raise Unscored(f"judge reply's {name} has an invalid rubric level: {level!r}")
    low, high = allowed[level]
    if low == high:
        return low
    # Some rubrics explicitly define ranges, e.g. B = 10–14. Preserve that
    # discretion, but require an integer inside the selected level's range.
    score = criterion.get("score")
    try:
        points = float(score) if score is not None and not isinstance(score, bool) else float("nan")
    except (TypeError, ValueError):
        points = float("nan")
    if not points.is_integer() or not low <= points <= high:
        raise Unscored(f"judge reply's {name} score must be an integer in [{low}, {high}]")
    return int(points)


def _derive_total_score(criteria, rubric_text):
    """Require every rubric criterion exactly once, then sum its level points.

    Ignore explanatory notes and empty padding outside the rubric. Never use
    the judge's numeric scores as a fallback for unreadable or invalid levels.
    """
    rubric_levels = _parse_rubric_levels(rubric_text)
    judged = {
        name: criterion
        for name, criterion in criteria.items()
        if CRITERION_KEY.fullmatch(name) and criterion not in (None, "", {}, [])
    }
    if set(judged) != set(rubric_levels):
        missing = sorted(set(rubric_levels) - set(judged))
        extra = sorted(set(judged) - set(rubric_levels))
        raise Unscored(f"judge criteria do not match rubric: missing={missing}, extra={extra}")
    return sum(_criterion_points(name, criterion, rubric_levels[name]) for name, criterion in judged.items())


def _score(response_text, rubric):
    try:
        result = _loads_lenient_json(response_text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise Unscored(f"judge reply is not a JSON object: {exc}") from exc
    if not isinstance(result, dict):
        raise Unscored("judge reply is not a JSON object")
    criteria = result.get("criteria")
    if not isinstance(criteria, dict) or not criteria:
        raise Unscored("judge reply has no criteria")
    total_score = _derive_total_score(criteria, rubric)
    reasoning = result.get("overall_reasoning", result.get("reasoning", "No reasoning provided"))
    # Clamp score to valid range, as upstream does.
    return max(0, min(100, total_score)), criteria, reasoning


def main():
    settings = _judge_settings()
    judge = {
        key: settings[key] for key in ("provider", "model", "reasoning_effort", "temperature", "max_output")
    }
    try:
        if not RUBRIC_PATH.exists():
            raise Unscored("rubric.txt not found in /tests/")
        rubric = RUBRIC_PATH.read_text()
        trace_path = VERIFIER_DIR / "trace.md"
        answer_path = VERIFIER_DIR / "answer.txt"
        trace_content = trace_path.read_text() if trace_path.exists() else ""
        answer_content = answer_path.read_text() if answer_path.exists() else ""

        if not trace_content and not answer_content:
            # Upstream rule: no outputs score 0 without a judge call.
            print("No output files found. Score: 0")
            _write_json("reward.json", {"reward": 0})
            _write_json(
                "evaluation.json",
                {
                    "status": "scored",
                    "rule": "no_output",
                    "total_score": 0,
                    "criteria": {},
                    "reasoning": "No output files found",
                    "judge": judge,
                },
            )
            return

        if not settings["model"]:
            raise Unscored("JUDGE_MODEL is not set")
        prompt = _build_prompt(rubric, trace_content, answer_content)
        response_text = _call_judge(settings, prompt)
        print(f"Raw response (first 1000 chars): {response_text[:1000]}...")
        total_score, criteria, reasoning = _score(response_text, rubric)
    except Exception as exc:
        # Unscored is not zero: no reward.json, so Harbor records
        # RewardFileNotFoundError and the grading job may retry the judgment.
        print(f"Unscored: {type(exc).__name__}: {exc}")
        _write_json(
            "evaluation.json",
            {
                "status": "unscored",
                "error_type": type(exc).__name__,
                "error": str(exc)[:2000],
                "judge": judge,
            },
        )
        return

    print(f"Total Score: {total_score}/100")
    _write_json("reward.json", {"reward": total_score / 100})
    _write_json(
        "evaluation.json",
        {
            "status": "scored",
            "total_score": total_score,
            "criteria": criteria,
            "reasoning": reasoning,
            "judge": judge,
        },
    )


if __name__ == "__main__":
    main()
