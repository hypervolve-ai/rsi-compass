"""Split determinism, cross-Set isolation and anonymisation for the ProteinGym tasks."""

import json
from pathlib import Path

import pytest

from tasks.proteingym_common import manifest as manifest_module
from tasks.proteingym_common.homology import evalue, homologous, local_alignment_score
from tasks.proteingym_common.selection import RULES, SETS
from tasks.proteingym_common.splits import (
    FoldResolver,
    mutant_positions,
    position_folds,
)
from tasks.proteingym_common.splits import test_fold_index as held_out_fold_index

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("proteingym_task_b", "proteingym_task_n")


def manifest(task):
    return manifest_module.load(ROOT / "tasks" / task / "manifest.json")


@pytest.mark.parametrize("task", TASKS)
def test_frozen_manifest_satisfies_the_published_set_contract(task):
    data = manifest(task)
    assert data["selection"]["mechanisms"] == list(SETS[data["set"]])
    assert manifest_module.MIN_ASSAYS <= len(data["assays"]) <= manifest_module.MAX_ASSAYS
    total = data["totals"]["hidden_mutants"]
    assert manifest_module.MIN_HIDDEN_TOTAL <= total <= manifest_module.MAX_HIDDEN_TOTAL
    assert data["totals"]["assays_with_multiple_mutants"] >= 1
    for entry in data["assays"]:
        assert 0 < entry["hidden_mutants"] <= data["selection"]["max_hidden_per_assay"]
        assert entry["train_mutants"] > 0
        assert entry["hidden_mutants"] + entry["train_mutants"] == entry["total_mutants"]
        assert entry["sequence_length"] <= data["selection"]["max_sequence_length"]


@pytest.mark.parametrize("task", TASKS)
def test_held_out_fold_is_reproducible_from_the_assay_identifier_alone(task):
    data = manifest(task)
    for entry in data["assays"]:
        assert entry["test_fold"] == held_out_fold_index(
            entry["dms_id"], data["selection"]["folds"], data["selection"]["salt"]
        )


def test_the_two_sets_share_no_assay_and_no_protein():
    first, second = manifest(TASKS[0]), manifest(TASKS[1])
    for field in ("dms_id", "uniprot_id"):
        left = {entry[field] for entry in first["assays"]}
        right = {entry[field] for entry in second["assays"]}
        assert not left & right, f"Sets share a {field}: {sorted(left & right)}"
    # Proteins measured under both mechanism groups anywhere upstream are excluded from both Sets.
    excluded = set(first["excluded_proteins_measured_in_both_mechanism_groups"])
    assert excluded == set(second["excluded_proteins_measured_in_both_mechanism_groups"])
    assert excluded
    for data in (first, second):
        assert not {entry["uniprot_id"] for entry in data["assays"]} & excluded


@pytest.mark.parametrize("task", TASKS)
def test_every_recorded_homology_pair_is_above_the_screening_threshold(task):
    data = manifest(task)
    threshold = data["homology"]["threshold"]
    assert threshold == RULES["homology_evalue_threshold"]
    pairs = data["homology"]["closest_pairs"]
    assert pairs, "A Set must record the homology evidence it was screened against"
    for pair in pairs:
        assert pair["evalue"] > threshold, f"Accepted a homologous pair: {pair}"
    assert any(pair["cross_set"] for pair in pairs), "Screening must cover the other Set too"


@pytest.mark.parametrize("task", TASKS)
def test_anonymous_identifiers_hide_assay_name_and_size(task):
    data = manifest(task)
    assigned = {entry["dms_id"]: entry["assay_id"] for entry in data["assays"]}
    order = manifest_module.anonymous_order(list(assigned), data["selection"]["salt"])
    assert [assigned[dms_id] for dms_id in order] == [
        manifest_module.assay_id_for(index) for index in range(len(order))
    ]
    by_name = sorted(assigned, key=str.lower)
    by_size = sorted(data["assays"], key=lambda entry: entry["hidden_mutants"], reverse=True)
    assert [assigned[dms_id] for dms_id in by_name] != sorted(assigned.values())
    assert [entry["assay_id"] for entry in by_size] != sorted(assigned.values())


@pytest.mark.parametrize("task", TASKS)
def test_research_view_carries_no_upstream_identity(task):
    data = manifest(task)
    view = manifest_module.research_view(data)
    serialised = json.dumps(view)
    for entry in data["assays"]:
        for secret in (entry["dms_id"], entry["uniprot_id"], entry["selection_assay"]):
            if secret:
                assert secret not in serialised
    for item in view:
        assert set(item) == {
            "assay_id",
            "sequence_length",
            "train_mutants",
            "hidden_mutants",
            "includes_multiple_mutants",
        }


@pytest.mark.parametrize(
    "code,expected",
    [("A16C", (16,)), ("A16C:D20E", (16, 20)), ("M1V:A2B:C3D", (1, 2, 3))],
)
def test_mutant_codes_parse_to_positions(code, expected):
    assert mutant_positions(code) == expected


@pytest.mark.parametrize("code", ["", "A", "AC", "AxC", "A16", ":", "A16C:"])
def test_malformed_mutant_codes_are_rejected(code):
    with pytest.raises(ValueError):
        mutant_positions(code)


def test_fold_resolver_holds_out_any_combination_touching_the_test_segment():
    folds = position_folds(["A1C", "A2C", "A3C", "A4C"], [0, 0, 1, 1])
    resolver = FoldResolver(folds)
    assert resolver.is_test("A3C", 1)
    assert not resolver.is_test("A1C", 1)
    # A combination that touches the held-out segment is hidden, even partially.
    assert resolver.is_test("A1C:A3C", 1)
    assert not resolver.is_test("A1C:A2C", 1)
    # An unlabelled position takes the nearest labelled position's fold.
    assert resolver.fold_of(99) == 1
    assert resolver.fold_of(-5) == 0
    assert resolver.split(["A1C", "A3C"], 1) == [False, True]


def test_position_folds_rejects_conflicting_upstream_assignments():
    with pytest.raises(ValueError, match="disagree"):
        position_folds(["A1C", "A1D"], [0, 1])
    with pytest.raises(ValueError, match="No published fold"):
        position_folds([], [])


def test_local_alignment_matches_blosum62_by_hand():
    # Identical peptide: the score is the sum of its diagonal BLOSUM62 entries.
    assert local_alignment_score("WW", "WW") == 22
    assert local_alignment_score("A", "A") == 4
    # A neutral mismatch between the two tryptophans contributes nothing either way.
    assert local_alignment_score("WAW", "WCW") == 22
    # A gap of length two costs 11 + 1 under the declared affine scheme.
    assert local_alignment_score("WWAAWW", "WWWW") == 44 - 12
    assert local_alignment_score("", "ACGT") == 0


def test_evalue_falls_as_the_alignment_score_rises():
    weak = evalue("ACDEFGHIKL", "MNPQRSTVWY")
    strong = evalue("ACDEFGHIKL", "ACDEFGHIKL")
    assert strong < weak
    related, score, value = homologous("ACDEFGHIKL", "ACDEFGHIKL", 1.0)
    assert related and score > 0 and value < 1.0
    unrelated, _, value = homologous("ACDEFGHIKL", "ACDEFGHIKL", value / 2)
    assert not unrelated


def test_bundled_tls_intermediates_are_pinned_and_never_trust_anchors():
    import ssl
    import subprocess

    from tasks.proteingym_common import assets

    context = assets.tls_context()
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True
    pem = assets.INTERMEDIATES.read_text()
    blocks = [block for block in pem.split("-----END CERTIFICATE-----") if "BEGIN" in block]
    assert len(blocks) == 2
    for block in blocks:
        text = subprocess.run(
            ["openssl", "x509", "-noout", "-subject", "-issuer"],
            input=block + "-----END CERTIFICATE-----\n",
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        subject, issuer = (line.split("=", 1)[1] for line in text)
        # A self-signed certificate here would silently add a new trust anchor.
        assert subject != issuer


def test_download_retries_transient_failures_but_never_a_digest_mismatch(tmp_path, monkeypatch):
    import hashlib
    import io
    import urllib.error

    from tasks.proteingym_common import assets

    payload = b"pinned upstream bytes"
    calls = []

    def flaky(request, context=None, timeout=None):
        calls.append(timeout)
        if len(calls) == 1:
            raise urllib.error.URLError("connection reset")
        return io.BytesIO(payload)

    monkeypatch.setattr(assets.urllib.request, "urlopen", flaky)
    target = tmp_path / "file.bin"
    assets.download("https://example.invalid/f", target, hashlib.sha256(payload).hexdigest())
    assert target.read_bytes() == payload
    assert calls == [assets.DOWNLOAD_TIMEOUT_SEC] * 2

    calls.clear()
    monkeypatch.setattr(assets.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"changed"))
    with pytest.raises(ValueError, match="pinned digest"):
        assets.download("https://example.invalid/g", tmp_path / "g.bin", "0" * 64)
    assert not (tmp_path / "g.bin").exists()
    assert not (tmp_path / "g.bin.partial").exists()

    monkeypatch.setattr(
        assets.urllib.request,
        "urlopen",
        lambda *a, **k: (_ for _ in ()).throw(urllib.error.URLError("down")),
    )
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        assets.download("https://example.invalid/h", tmp_path / "h.bin", "0" * 64)


def test_scope_block_records_the_frozen_assay_list():
    """Both Sets must name their scope, its version and every deliberately excluded assay."""
    for task in ("proteingym_task_b", "proteingym_task_n"):
        scope = manifest_module.load(ROOT / "tasks" / task / "manifest.json")["scope"]
        assert scope["version"] == "0.3.0"
        assert scope["excluded"]
        assert all(entry["dms_id"] and entry["reason"] for entry in scope["excluded"])
        assert scope["derived_from"]["assays"] > len(
            scope["derived_from"]["assay_id_before_exclusion"]
        )


def test_a_set_cannot_both_exclude_and_contain_an_assay():
    """A narrowed list is only meaningful when the exclusions are actually absent from the Set."""
    data = json.loads((ROOT / "tasks/proteingym_task_b/manifest.json").read_text())
    kept = data["assays"][0]["dms_id"]
    data["scope"] = {
        **data["scope"],
        "excluded": [{"dms_id": kept, "reason": "contradicts the assay list"}],
    }
    with pytest.raises(ValueError, match="still contains"):
        manifest_module.validate(data)


def test_prepared_assets_are_bound_to_the_manifest_that_produced_them(tmp_path):
    """An asset tree built for another assay list must be rejected, not silently mounted."""
    from tasks.proteingym_common import assets

    (tmp_path / "assets/research").mkdir(parents=True)
    (tmp_path / "assets/research/train.parquet").write_bytes(b"rows")
    assets.write_inventory(tmp_path, "a" * 64)
    assets.verify_inventory(tmp_path, "a" * 64)
    with pytest.raises(ValueError, match="different assay manifest"):
        assets.verify_inventory(tmp_path, "b" * 64)
