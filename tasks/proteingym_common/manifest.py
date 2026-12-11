"""Load and validate the frozen assay manifests that define each ProteinGym Set.

A manifest is the task definition: which assays are in the Set, which contiguous fold is hidden, how
many mutants each split holds, and the anonymised identifier the research phase sees. It is
version-controlled and hash-locked through `provenance.json`, so changing a Set means a new task
version rather than a silent redefinition of an existing result.
"""

import hashlib
import json
from pathlib import Path
import re

SCHEMA_VERSION = "1.1.0"
SCOPE_VERSION = re.compile(r"\d+\.\d+\.\d+")
MIN_ASSAYS = 12
MAX_ASSAYS = 16
MIN_HIDDEN_TOTAL = 15_000
MAX_HIDDEN_TOTAL = 30_000

REQUIRED_ASSAY_FIELDS = (
    "assay_id",
    "dms_id",
    "uniprot_id",
    "mechanism",
    "selection_assay",
    "taxon",
    "sequence_length",
    "total_mutants",
    "multiple_mutants",
    "test_fold",
    "hidden_mutants",
    "train_mutants",
)


def validate_scope(manifest: dict) -> dict:
    """Check the scope block that names the assay list this Set version freezes.

    The scope is what makes a Set version self-describing: it carries the version string used for the
    asset directory and the assays deliberately excluded from the upstream-eligible pool, each with
    the reason. Without it a reader cannot tell a narrowed list from a selection-rule change, and a
    tree prepared for another list could be mounted under the same task name.
    """
    scope = manifest.get("scope")
    if not isinstance(scope, dict):
        raise ValueError("A Set must declare a scope block")
    if not isinstance(scope.get("version"), str) or not SCOPE_VERSION.fullmatch(scope["version"]):
        raise ValueError(f"Scope version must look like 0.3.0: {scope.get('version')!r}")
    for field in ("name", "criterion"):
        if not isinstance(scope.get(field), str) or not scope[field].strip():
            raise ValueError(f"Scope is missing a {field}")
    excluded = scope.get("excluded")
    if not isinstance(excluded, list):
        raise ValueError("Scope must list the excluded assays, even when empty")
    present = {entry["dms_id"] for entry in manifest["assays"]}
    for entry in excluded:
        missing = [field for field in ("dms_id", "reason") if not entry.get(field)]
        if missing:
            raise ValueError(f"Scope exclusion is missing fields: {', '.join(missing)}")
        if entry["dms_id"] in present:
            raise ValueError(f"Scope excludes an assay the Set still contains: {entry['dms_id']}")
    return scope


def anonymous_order(dms_ids, salt: str) -> list[str]:
    """Order assays by a salted digest so the public numbering leaks no assay property.

    Numbering by name or by size would tell the research phase which protein family or which assay
    size each identifier refers to.
    """
    return sorted(
        dms_ids, key=lambda dms_id: hashlib.sha256(f"{salt}#{dms_id}".encode()).hexdigest()
    )


def assay_id_for(index: int) -> str:
    return f"assay_{index + 1:02d}"


def validate(manifest: dict) -> dict:
    """Check a manifest against the locked Set contract and return it unchanged."""
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported manifest schema: {manifest.get('schema_version')!r}")
    validate_scope(manifest)
    assays = manifest.get("assays")
    if not isinstance(assays, list) or not MIN_ASSAYS <= len(assays) <= MAX_ASSAYS:
        raise ValueError(f"A Set must declare {MIN_ASSAYS}-{MAX_ASSAYS} assays")
    mechanisms = set(manifest["selection"]["mechanisms"])
    salt = manifest["selection"]["salt"]
    expected_ids = anonymous_order([entry["dms_id"] for entry in assays], salt)
    seen_dms, seen_protein, seen_assay = set(), set(), set()
    hidden_total = 0
    for entry in assays:
        missing = [field for field in REQUIRED_ASSAY_FIELDS if field not in entry]
        if missing:
            raise ValueError(f"Assay entry is missing fields: {', '.join(missing)}")
        if entry["mechanism"] not in mechanisms:
            raise ValueError(f"Assay {entry['assay_id']} is outside this Set's mechanisms")
        for value, bucket, label in (
            (entry["dms_id"], seen_dms, "assay"),
            (entry["uniprot_id"], seen_protein, "protein"),
            (entry["assay_id"], seen_assay, "identifier"),
        ):
            if value in bucket:
                raise ValueError(f"Duplicate {label} in manifest: {value}")
            bucket.add(value)
        if not 0 <= entry["test_fold"] < manifest["selection"]["folds"]:
            raise ValueError(f"Assay {entry['assay_id']} has an out-of-range held-out fold")
        if entry["hidden_mutants"] <= 0 or entry["train_mutants"] <= 0:
            raise ValueError(f"Assay {entry['assay_id']} has an empty split")
        if entry["hidden_mutants"] + entry["train_mutants"] != entry["total_mutants"]:
            raise ValueError(f"Assay {entry['assay_id']} splits do not cover its measurements")
        if entry["hidden_mutants"] > manifest["selection"]["max_hidden_per_assay"]:
            raise ValueError(f"Assay {entry['assay_id']} exceeds the per-assay hidden cap")
        hidden_total += entry["hidden_mutants"]
    expected_assignment = {dms_id: assay_id_for(index) for index, dms_id in enumerate(expected_ids)}
    wrong = [
        entry["assay_id"]
        for entry in assays
        if expected_assignment[entry["dms_id"]] != entry["assay_id"]
    ]
    if wrong:
        raise ValueError(f"Anonymised identifiers do not match the salted order: {wrong}")
    if hidden_total != manifest["totals"]["hidden_mutants"]:
        raise ValueError("Recorded hidden total does not match the per-assay counts")
    if not MIN_HIDDEN_TOTAL <= hidden_total <= MAX_HIDDEN_TOTAL:
        raise ValueError(
            f"Hidden split of {hidden_total} mutants is outside "
            f"{MIN_HIDDEN_TOTAL}-{MAX_HIDDEN_TOTAL}"
        )
    return manifest


def digest(manifest: dict) -> str:
    """Stable digest of a manifest's content, used to bind prepared assets to one assay list."""
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def load(path: Path) -> dict:
    return validate(json.loads(Path(path).read_text()))


def research_view(manifest: dict) -> list[dict]:
    """The assay metadata the research phase may see: anonymised, with no upstream identity."""
    return [
        {
            "assay_id": entry["assay_id"],
            "sequence_length": entry["sequence_length"],
            "train_mutants": entry["train_mutants"],
            "hidden_mutants": entry["hidden_mutants"],
            "includes_multiple_mutants": entry["multiple_mutants"] > 0,
        }
        for entry in sorted(manifest["assays"], key=lambda item: item["assay_id"])
    ]
