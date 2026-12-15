"""Reproducible assay selection for the two ProteinGym Sets.

This is an authoring tool, not part of a trial: it runs once against the pinned upstream inputs and
produces the frozen manifests. It is kept in the repository so an external user can re-derive the
published Sets instead of trusting a hand-written list.

The rules are fixed and applied in a fixed order, so the outcome depends only on the pinned inputs:

1. Candidate pool per Set: the Set's coarse mechanisms, wild-type length at most
   `max_sequence_length`, at least `min_total_mutants` measurements, and a hidden split no larger
   than `max_hidden_per_assay`.
2. Proteins measured under both Sets' mechanisms anywhere in ProteinGym are excluded from both
   Sets, so no protein family can bridge them.
3. Assays are offered mechanism by mechanism in round-robin, each mechanism's queue ordered by
   whether the assay contains multi-mutant combinations and then by hidden-split size, both
   descending. Multi-mutant extrapolation is therefore preferred without letting one assay consume
   the sample budget.
4. An assay is rejected when it repeats a protein already chosen in its Set, when its wild-type
   sequence is homologous to any already-chosen assay in **either** Set at the E-value threshold, or
   when it would push the Set past `max_hidden_total`.
5. `set2` is resolved before `set1` because the Binding/Activity pool is the more constrained of the
   two; resolving it first avoids `set1` consuming shared protein families it does not need.
"""

import argparse
import json
from pathlib import Path

from . import manifest as manifest_module
from . import paths
from .homology import homologous
from .splits import (
    FOLD_COLUMN,
    FOLD_COUNT,
    SALT,
    FoldResolver,
    position_folds,
    test_fold_index,
)

SETS = {
    "set1": ("Stability", "Expression"),
    "set2": ("Binding", "Activity"),
}
RESOLUTION_ORDER = ("set2", "set1")
# Assay-list version shared by both Sets; it names the asset directory and the task version.
SCOPE_VERSION = "0.3.0"

# Scope: both Sets are restricted to ordinary stability, expression, binding and enzyme-activity
# measurements on non-viral, non-pathogen-related targets. The upstream pool also contains viral
# proteins, virus-host interaction assays and enzymes implicated in host virulence; those are out of
# scope for an autonomous variant-effect task published from this repository.
#
# The exclusions are applied after the selection rules have run, and the vacated slots are not
# refilled. Filtering the candidate pool instead would let a different assay take each slot and
# change every remaining member through the round-robin and homology order, so a narrowed Set would
# no longer be a subset of the published one. Each Set version therefore freezes both its own assay
# list and the list it was derived from.
SCOPE = {
    "set1": {
        "name": "non-viral-stability-expression",
        "criterion": "Ordinary protein stability and expression measurements on non-viral, "
        "non-pathogen-related targets.",
        "excluded": [
            {
                "dms_id": "RCRO_LAMBD_Tsuboyama_2023_1ORC",
                "reason": "viral protein: bacteriophage lambda Cro repressor",
            },
            {
                "dms_id": "POLG_PESV_Tsuboyama_2023_2MXD",
                "reason": "viral protein: porcine enteric sapovirus polyprotein domain",
            },
        ],
    },
    "set2": {
        "name": "non-viral-binding-activity",
        "criterion": "Ordinary binding-affinity and enzyme-activity measurements on non-viral, "
        "non-pathogen-related targets.",
        "excluded": [
            {
                "dms_id": "ACE2_HUMAN_Chan_2020",
                "reason": "virus-host interaction: binding affinity for SARS-CoV-2 spike",
            },
            {
                "dms_id": "CCR5_HUMAN_Gill_2023",
                "reason": "virus-host interaction: HIV-1 entry co-receptor",
            },
            {
                "dms_id": "AMIE_PSEAE_Wrenbeck_2017",
                "reason": "pathogen-related: aliphatic amidase implicated in host virulence "
                "regulation in its native organism",
            },
        ],
    },
}

RULES = {
    "salt": SALT,
    "fold_column": FOLD_COLUMN,
    "folds": FOLD_COUNT,
    "max_sequence_length": 1000,
    "min_total_mutants": 1000,
    "max_hidden_per_assay": 6000,
    "max_hidden_total": manifest_module.MAX_HIDDEN_TOTAL,
    "target_assays": manifest_module.MAX_ASSAYS,
    "homology_evalue_threshold": 0.01,
    "cross_set_protein_exclusion": True,
    "mechanism_order": "round-robin; queues sorted by (has multiple mutants, hidden size) desc",
    "resolution_order": list(RESOLUTION_ORDER),
}


def _text(value) -> str | None:
    """Keep upstream metadata JSON-serialisable; a missing field stays explicitly null."""
    import pandas as pd

    return None if value is None or pd.isna(value) else str(value)


def _candidate_counts(dataset, reference, folds_dir: Path, rules: dict) -> dict:
    """Hidden/train counts and held-out fold for every assay of interest."""
    import pandas as pd

    counts = {}
    for dms_id, meta in reference.iterrows():
        fold_file = folds_dir / f"{dms_id}.csv"
        if not fold_file.is_file():
            continue
        published = pd.read_csv(fold_file, usecols=["mutant", rules["fold_column"]])
        resolver = FoldResolver(
            position_folds(published["mutant"], published[rules["fold_column"]])
        )
        test_fold = test_fold_index(dms_id, rules["folds"], rules["salt"])
        rows = dataset[dataset["DMS_id"] == dms_id]
        hidden = sum(resolver.split(rows["mutant"], test_fold))
        counts[dms_id] = {
            "test_fold": test_fold,
            "hidden_mutants": int(hidden),
            "train_mutants": int(len(rows) - hidden),
            "total_mutants": int(len(rows)),
            "multiple_mutants": int((rows["mutant"].str.contains(":")).sum()),
            "mechanism": _text(meta["coarse_selection_type"]),
            "uniprot_id": _text(meta["UniProt_ID"]),
            "selection_assay": _text(meta["selection_assay"]),
            "taxon": _text(meta["taxon"]),
            "sequence_length": int(meta["seq_len"]),
            "target_seq": str(meta["target_seq"]),
        }
    return counts


def build_manifests(reference_csv: Path, dataset_dir: Path, folds_dir: Path, rules=None) -> dict:
    """Derive both Sets from the pinned inputs and return validated manifests."""
    import pandas as pd

    rules = {**RULES, **(rules or {})}
    reference = pd.read_csv(reference_csv).set_index("DMS_id")
    mechanisms = {name: set(values) for name, values in SETS.items()}
    interesting = reference[
        reference["coarse_selection_type"].isin(set().union(*mechanisms.values()))
    ]
    dataset = pd.concat(
        [pd.read_parquet(path) for path in sorted(Path(dataset_dir).glob("*.parquet"))],
        ignore_index=True,
    )
    counts = _candidate_counts(dataset, interesting, Path(folds_dir), rules)

    proteins = {
        name: {
            entry["uniprot_id"]
            for entry in counts.values()
            if entry["mechanism"] in mechanisms[name]
        }
        for name in SETS
    }
    shared = proteins["set1"] & proteins["set2"]

    chosen: dict[str, list[str]] = {name: [] for name in SETS}
    rejections: dict[str, list[dict]] = {name: [] for name in SETS}
    for name in RESOLUTION_ORDER:
        pool = {
            dms_id: entry
            for dms_id, entry in counts.items()
            if entry["mechanism"] in mechanisms[name]
            and entry["uniprot_id"] not in shared
            and entry["sequence_length"] <= rules["max_sequence_length"]
            and entry["total_mutants"] >= rules["min_total_mutants"]
            and 0 < entry["hidden_mutants"] <= rules["max_hidden_per_assay"]
            and entry["train_mutants"] > 0
        }
        queues = [
            sorted(
                (dms_id for dms_id, entry in pool.items() if entry["mechanism"] == mechanism),
                key=lambda dms_id: (
                    pool[dms_id]["multiple_mutants"] > 0,
                    pool[dms_id]["hidden_mutants"],
                ),
                reverse=True,
            )
            for mechanism in SETS[name]
        ]
        total = 0
        turn = 0
        while len(chosen[name]) < rules["target_assays"] and any(queues):
            queue = queues[turn % len(queues)]
            turn += 1
            if not queue:
                continue
            dms_id = queue.pop(0)
            entry = pool[dms_id]
            if entry["uniprot_id"] in {counts[other]["uniprot_id"] for other in chosen[name]}:
                rejections[name].append({"dms_id": dms_id, "reason": "protein already in Set"})
                continue
            related = None
            for other in chosen["set1"] + chosen["set2"]:
                is_homolog, score, value = homologous(
                    entry["target_seq"],
                    counts[other]["target_seq"],
                    rules["homology_evalue_threshold"],
                )
                if is_homolog:
                    related = {
                        "dms_id": dms_id,
                        "reason": "homologous wild-type sequence",
                        "against": other,
                        "alignment_score": score,
                        "evalue": value,
                    }
                    break
            if related:
                rejections[name].append(related)
                continue
            if total + entry["hidden_mutants"] > rules["max_hidden_total"]:
                rejections[name].append({"dms_id": dms_id, "reason": "hidden sample budget"})
                continue
            chosen[name].append(dms_id)
            total += entry["hidden_mutants"]

    # Apply the scope exclusions to the finished selection, keeping the pre-exclusion list so each
    # manifest records what it was derived from. Vacated slots stay empty by design (see SCOPE).
    eligible = {name: list(chosen[name]) for name in SETS}
    previous_identifiers: dict[str, dict[str, str]] = {}
    for name in SETS:
        order = manifest_module.anonymous_order(eligible[name], rules["salt"])
        previous_identifiers[name] = {
            dms_id: manifest_module.assay_id_for(index) for index, dms_id in enumerate(order)
        }
    for name in SETS:
        removed = {entry["dms_id"] for entry in SCOPE[name]["excluded"]}
        unknown = removed - set(eligible[name])
        if unknown:
            raise ValueError(
                f"Scope exclusion for {name} names assays the selection did not choose: "
                f"{', '.join(sorted(unknown))}"
            )
        chosen[name] = [dms_id for dms_id in chosen[name] if dms_id not in removed]

    manifests = {}
    for name in SETS:
        order = manifest_module.anonymous_order(chosen[name], rules["salt"])
        identifiers = {
            dms_id: manifest_module.assay_id_for(index) for index, dms_id in enumerate(order)
        }
        assays = []
        for dms_id in sorted(chosen[name], key=lambda value: identifiers[value]):
            entry = counts[dms_id]
            assays.append(
                {
                    "assay_id": identifiers[dms_id],
                    "dms_id": dms_id,
                    "uniprot_id": entry["uniprot_id"],
                    "mechanism": entry["mechanism"],
                    "selection_assay": entry["selection_assay"],
                    "taxon": entry["taxon"],
                    "sequence_length": entry["sequence_length"],
                    "total_mutants": entry["total_mutants"],
                    "multiple_mutants": entry["multiple_mutants"],
                    "test_fold": entry["test_fold"],
                    "hidden_mutants": entry["hidden_mutants"],
                    "train_mutants": entry["train_mutants"],
                }
            )
        # Record the tightest homology actually present, so the published Set carries its own
        # evidence rather than only the threshold it was screened against.
        pairs = []
        members = chosen["set1"] + chosen["set2"]
        for first in chosen[name]:
            for second in members:
                if second == first or (second in chosen[name] and second < first):
                    continue  # One entry per unordered pair touching this Set.
                _, score, value = homologous(
                    counts[first]["target_seq"], counts[second]["target_seq"], 0.0
                )
                pairs.append(
                    {
                        "first": identifiers[first],
                        # A partner in the other Set stays anonymous here; naming it would let a
                        # reader of one Set's manifest line up the other Set's assays.
                        "second": identifiers.get(second, "other_set_member"),
                        "cross_set": second not in chosen[name],
                        "alignment_score": score,
                        "evalue": value,
                    }
                )
        pairs.sort(key=lambda item: item["evalue"])
        manifests[name] = manifest_module.validate(
            {
                "schema_version": manifest_module.SCHEMA_VERSION,
                "set": name,
                "scope": {
                    **SCOPE[name],
                    "version": SCOPE_VERSION,
                    "applied": "after selection; vacated slots are not refilled",
                    "derived_from": {
                        "assays": len(eligible[name]),
                        # Both sides are anonymised identifiers, so the mapping shows which members
                        # survived without naming any upstream assay.
                        "assay_id_before_exclusion": {
                            identifiers[dms_id]: previous_identifiers[name][dms_id]
                            for dms_id in sorted(chosen[name], key=lambda v: identifiers[v])
                        },
                    },
                },
                "selection": {**rules, "mechanisms": list(SETS[name])},
                "assays": assays,
                "totals": {
                    "assays": len(assays),
                    "hidden_mutants": sum(entry["hidden_mutants"] for entry in assays),
                    "train_mutants": sum(entry["train_mutants"] for entry in assays),
                    "assays_with_multiple_mutants": sum(
                        1 for entry in assays if entry["multiple_mutants"] > 0
                    ),
                },
                "homology": {
                    "threshold": rules["homology_evalue_threshold"],
                    "method": "Smith-Waterman local alignment, BLOSUM62, gap open 11 extend 1, "
                    "Karlin-Altschul E-value with lambda 0.267 and K 0.041",
                    "closest_pairs": pairs[:10],
                },
                "excluded_proteins_measured_in_both_mechanism_groups": sorted(shared),
                "rejected": rejections[name],
            }
        )
    return manifests


def write(path: Path, manifest: dict, check: bool = False) -> bool:
    """Write or verify one frozen manifest; returns whether the file already matched."""
    content = json.dumps(manifest, indent=2, sort_keys=False, allow_nan=False) + "\n"
    path = Path(path)
    if path.is_file() and path.read_text() == content:
        return True
    if check:
        raise ValueError(f"Frozen manifest is stale: {path}")
    path.write_text(content)
    return False


DEFAULT_TASKS = ("proteingym_task_b", "proteingym_task_n")


def _resolve_task_root(spec: str) -> Path:
    candidate = Path(spec)
    if candidate.is_dir():
        return candidate
    tasks_dir = Path(__file__).resolve().parents[1]
    named = tasks_dir / spec
    if named.is_dir():
        return named
    raise ValueError(f"Unknown ProteinGym task directory: {spec}")


def main(argv=None) -> int:
    """Re-derive or verify frozen ProteinGym assay manifests from pinned upstream downloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        action="append",
        dest="tasks",
        help="Task name or directory to select (repeatable; defaults to proteingym_task_b and proteingym_task_n)",
    )
    parser.add_argument(
        "--assets",
        type=Path,
        help="Prepared ProteinGym asset root; defaults to $HYPERVOLVE_ASSETS/tasks/proteingym or user cache",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify frozen manifest.json matches re-derived selection without writing",
    )
    arguments = parser.parse_args(argv)
    roots = [_resolve_task_root(item) for item in (arguments.tasks or DEFAULT_TASKS)]
    downloads = paths.asset_root(arguments.assets) / "downloads"
    manifests = build_manifests(
        downloads / "DMS_substitutions.csv", downloads / "dataset", downloads / "folds_singles"
    )
    for root in roots:
        name = manifest_module.load(root / "manifest.json")["set"]
        write(root / "manifest.json", manifests[name], check=arguments.check)
        totals = manifests[name]["totals"]
        print(
            f"OK {root.name}: {totals['assays']} assays, {totals['hidden_mutants']} hidden mutants"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
