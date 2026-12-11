"""Contiguous held-out splits derived from ProteinGym's official cross-validation folds.

ProteinGym publishes `fold_contiguous_5` per single mutant: the five folds partition the mutated
positions into contiguous sequence segments, so holding one out asks a model to extrapolate to a
region of the protein it never saw. This module reuses those published assignments and extends them
to multi-mutant rows, which the upstream multiples files do not label with a contiguous fold.

Rules, fixed for every assay in both Sets:

* The held-out fold index is derived from the assay identifier with a fixed salt, so the choice is
  reproducible from the manifest alone and is not tuned per assay.
* A position's fold comes from the published single-mutant assignment. Positions that appear only in
  multi-mutant rows take the fold of the nearest labelled position, breaking ties toward the lower
  position, which keeps the segment structure contiguous.
* A mutant belongs to the hidden test split when **any** of its mutated positions falls in the
  held-out fold. A combination that touches the held-out segment is therefore never visible during
  research, even partially.
"""

import hashlib

FOLD_COUNT = 5
FOLD_COLUMN = "fold_contiguous_5"
SALT = "hypervolve-proteingym-v1"


def test_fold_index(assay_id: str, folds: int = FOLD_COUNT, salt: str = SALT) -> int:
    """Pick one published fold as the hidden test segment, deterministically per assay."""
    digest = hashlib.sha256(f"{salt}:{assay_id}".encode()).hexdigest()
    return int(digest, 16) % folds


def mutant_positions(mutant: str) -> tuple[int, ...]:
    """Parse ProteinGym mutant codes such as `A16C` or `A16C:D20E` into 1-based positions."""
    positions = []
    for token in str(mutant).split(":"):
        token = token.strip()
        digits = token[1:-1]
        if (
            len(token) < 3
            or not token[0].isalpha()
            or not token[-1].isalpha()
            or not digits.isdigit()
        ):
            raise ValueError(f"Malformed mutant code: {mutant!r}")
        positions.append(int(digits))
    if not positions:
        raise ValueError(f"Malformed mutant code: {mutant!r}")
    return tuple(positions)


def position_folds(mutants, folds) -> dict[int, int]:
    """Map mutated positions to their published contiguous fold."""
    mapping: dict[int, int] = {}
    for mutant, fold in zip(mutants, folds):
        for position in mutant_positions(mutant):
            value = int(fold)
            previous = mapping.setdefault(position, value)
            if previous != value:
                raise ValueError(
                    f"Upstream folds disagree for position {position}: {previous} and {value}"
                )
    if not mapping:
        raise ValueError("No published fold assignments were provided")
    return mapping


class FoldResolver:
    """Resolve a mutant to the published folds, extending to unlabelled positions."""

    def __init__(self, folds: dict[int, int]):
        self.folds = dict(folds)
        self._known = sorted(self.folds)

    def fold_of(self, position: int) -> int:
        fold = self.folds.get(position)
        if fold is not None:
            return fold
        # Nearest labelled position, lower position first on a tie.
        nearest = min(self._known, key=lambda known: (abs(known - position), known))
        return self.folds[nearest]

    def is_test(self, mutant: str, test_fold: int) -> bool:
        return any(self.fold_of(position) == test_fold for position in mutant_positions(mutant))

    def split(self, mutants, test_fold: int) -> list[bool]:
        return [self.is_test(mutant, test_fold) for mutant in mutants]
