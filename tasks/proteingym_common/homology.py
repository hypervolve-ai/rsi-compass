"""Sequence homology screening for cross-assay and cross-Set leakage control.

Assay selection must not place two homologous wild-type sequences in the same Set or in different
Sets, because a research system could then transfer a learned fitness landscape across what the
benchmark presents as independent proteins. Screening uses a local (Smith-Waterman) alignment with
affine gaps and the BLOSUM62 Karlin-Altschul parameters, so a pair is rejected by an E-value rather
than by a raw identity percentage. Identity alone hides both short spurious matches between
unrelated short domains and genuine remote homology at low identity.

The implementation is deliberately dependency-free: the frozen manifests record the E-value that
justified every accepted pair, so repository tests must be able to recompute those numbers without
installing an alignment toolkit.
"""

import math

from .blosum62 import GAP_EXTEND, GAP_OPEN, K, LAMBDA, MATRIX


def local_alignment_score(first: str, second: str) -> int:
    """Return the optimal local alignment score under BLOSUM62 with affine gaps.

    Scores match Biopython's PairwiseAligner in local mode with open_gap_score=-11 and
    extend_gap_score=-1, where a gap of length L costs 11 + (L - 1).
    """
    if not first or not second:
        return 0
    width = len(second) + 1
    # Gotoh's three-matrix recursion, kept as flat rows so long sequences stay cheap.
    previous_h = [0] * width
    previous_f = [-(1 << 30)] * width
    best = 0
    for residue in first:
        row = MATRIX
        current_h = [0] * width
        current_f = [-(1 << 30)] * width
        current_e = -(1 << 30)
        for index in range(1, width):
            # Gap in `first` (horizontal move) and gap in `second` (vertical move).
            current_e = max(current_h[index - 1] + GAP_OPEN, current_e + GAP_EXTEND)
            current_f[index] = max(previous_h[index] + GAP_OPEN, previous_f[index] + GAP_EXTEND)
            try:
                substitution = row[residue, second[index - 1]]
            except KeyError:
                # Unknown symbols are scored as the matrix's wildcard, never skipped, so a
                # non-standard residue cannot silently shorten an alignment.
                substitution = row["X", "X"]
            diagonal = previous_h[index - 1] + substitution
            value = max(0, diagonal, current_e, current_f[index])
            current_h[index] = value
            if value > best:
                best = value
        previous_h, previous_f = current_h, current_f
    return best


def evalue(first: str, second: str, score: int | None = None) -> float:
    """Karlin-Altschul E-value for a local alignment score between two sequences."""
    if score is None:
        score = local_alignment_score(first, second)
    return K * len(first) * len(second) * math.exp(-LAMBDA * score)


def homologous(first: str, second: str, threshold: float) -> tuple[bool, int, float]:
    """Report whether two sequences are related at or below an E-value threshold."""
    score = local_alignment_score(first, second)
    value = evalue(first, second, score)
    return value <= threshold, score, value
