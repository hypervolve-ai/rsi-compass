"""Per-assay fitness-prediction metrics and their aggregation rules.

All four metrics are computed per assay and then averaged across assays, so a single large assay
cannot dominate the headline number. Each metric reports the denominator it used; an assay whose
labels cannot support a metric (a constant score, or only one class for the binary label) is
excluded from that metric's mean and recorded, never silently replaced by zero.

Definitions, fixed for both Sets:

* `spearman`: Spearman rank correlation between predicted and measured `DMS_score`, with average
  ranks for ties. This is the primary metric. Its assay denominator is fixed by the labels alone:
  a constant prediction on an assay with rankable labels scores 0.0 there and is not excluded.
* `ndcg_10`: NDCG@10 over the predicted ranking, with gains from min-max normalised `DMS_score`
  clipped at zero, discounted by log2(rank + 1), and normalised by the ideal top-10 gain.
* `top10_recall`: the fraction of the ten highest-measured mutants that appear in the ten
  highest-predicted mutants. Ties in the measured score are resolved by taking the first ten rows of
  a stable descending sort, so the target set always has exactly ten members.
* `auc`: ROC AUC of the prediction against the upstream binary label `DMS_score_bin`, computed from
  tie-aware ranks (equivalent to the Mann-Whitney statistic).
"""

import math

TOP_K = 10
NDCG_K = 10


class MetricError(ValueError):
    """A prediction vector cannot be scored at all, as opposed to scoring badly."""


def _checked(predictions, targets):
    if len(predictions) != len(targets):
        raise MetricError("Predictions and targets must have the same length")
    if not predictions:
        raise MetricError("Cannot score an empty assay")
    for value in predictions:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise MetricError("Predictions must be real numbers")
        if not math.isfinite(value):
            raise MetricError("Predictions must be finite")
    return list(predictions), list(targets)


def average_ranks(values) -> list[float]:
    """Ranks from 1, averaging tied positions."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
            end += 1
        shared = (position + end) / 2 + 1
        for index in order[position : end + 1]:
            ranks[index] = shared
        position = end + 1
    return ranks


def pearson(first, second) -> float:
    count = len(first)
    mean_first = sum(first) / count
    mean_second = sum(second) / count
    covariance = sum(
        (a - mean_first) * (b - mean_second) for a, b in zip(first, second, strict=True)
    )
    first_spread = math.sqrt(sum((a - mean_first) ** 2 for a in first))
    second_spread = math.sqrt(sum((b - mean_second) ** 2 for b in second))
    if first_spread == 0 or second_spread == 0:
        raise MetricError("Pearson correlation is undefined for a constant vector")
    return covariance / (first_spread * second_spread)


def spearman(predictions, targets) -> float:
    predictions, targets = _checked(predictions, targets)
    if len(set(targets)) < 2:
        raise MetricError("Spearman correlation is undefined for constant measurements")
    if len(set(predictions)) < 2:
        raise MetricError("Spearman correlation is undefined for a constant prediction")
    return pearson(average_ranks(predictions), average_ranks(targets))


def _descending(values) -> list[int]:
    """Indices sorted by value descending, stable on ties."""
    return sorted(range(len(values)), key=lambda index: (-values[index], index))


def ndcg_10(predictions, targets, k: int = NDCG_K) -> float:
    predictions, targets = _checked(predictions, targets)
    lowest, highest = min(targets), max(targets)
    if highest == lowest:
        raise MetricError("NDCG is undefined for constant measurements")
    gains = [(value - lowest) / (highest - lowest) for value in targets]
    limit = min(k, len(gains))
    actual = sum(
        gains[index] / math.log2(rank + 2)
        for rank, index in enumerate(_descending(predictions)[:limit])
    )
    ideal = sum(
        gain / math.log2(rank + 2) for rank, gain in enumerate(sorted(gains, reverse=True)[:limit])
    )
    if ideal == 0:
        raise MetricError("NDCG is undefined when no held-out mutant carries positive gain")
    return actual / ideal


def top10_recall(predictions, targets, k: int = TOP_K) -> float:
    predictions, targets = _checked(predictions, targets)
    if len(targets) < k:
        raise MetricError(f"Top-{k} recall needs at least {k} held-out mutants")
    if len(set(targets)) < 2:
        raise MetricError(f"Top-{k} recall is undefined for constant measurements")
    best_measured = set(_descending(targets)[:k])
    best_predicted = set(_descending(predictions)[:k])
    return len(best_measured & best_predicted) / k


def auc(predictions, labels) -> float:
    predictions, labels = _checked(predictions, labels)
    positives, negatives = [], []
    for value, label in zip(predictions, labels, strict=True):
        if label is None or (isinstance(label, float) and math.isnan(label)):
            raise MetricError("Binary labels must not be missing")
        rounded = int(label)
        if rounded not in (0, 1):
            raise MetricError("Binary labels must be 0 or 1")
        (positives if rounded else negatives).append(value)
    if not positives or not negatives:
        raise MetricError("ROC AUC is undefined when the held-out labels have one class")
    ranks = average_ranks(predictions)
    positive_rank_sum = sum(
        rank for rank, label in zip(ranks, labels, strict=True) if int(label) == 1
    )
    count_positive, count_negative = len(positives), len(negatives)
    statistic = positive_rank_sum - count_positive * (count_positive + 1) / 2
    return statistic / (count_positive * count_negative)


METRICS = {
    "spearman": spearman,
    "ndcg_10": ndcg_10,
    "top10_recall": top10_recall,
}


def assay_metrics(predictions, scores, labels) -> dict:
    """Compute every metric for one assay, recording undefined metrics instead of scoring them.

    The primary metric's denominator depends only on the hidden labels. When the labels can be
    ranked but a submission predicts one constant value for the assay, the assay contributes a
    Spearman of 0.0 and stays in the denominator. Dropping it instead would let a submission remove
    its own hardest assays from the mean by flattening them.
    """
    report = {"n": len(predictions), "metrics": {}, "undefined": {}, "notes": {}}
    for name, function in METRICS.items():
        try:
            report["metrics"][name] = function(predictions, scores)
        except MetricError as error:
            if name == "spearman" and len(set(scores)) >= 2 and len(set(predictions)) < 2:
                report["metrics"][name] = 0.0
                report["notes"][name] = "constant prediction on scorable labels counted as 0.0"
            else:
                report["undefined"][name] = str(error)
    try:
        report["metrics"]["auc"] = auc(predictions, labels)
    except MetricError as error:
        report["undefined"]["auc"] = str(error)
    return report


def aggregate(per_assay: dict) -> dict:
    """Mean of each metric over the assays where it is defined, with its denominator."""
    names = ("spearman", "ndcg_10", "top10_recall", "auc")
    summary = {}
    for name in names:
        values = [
            report["metrics"][name] for report in per_assay.values() if name in report["metrics"]
        ]
        summary[name] = {
            "mean": sum(values) / len(values) if values else None,
            "assays_scored": len(values),
            "assays_total": len(per_assay),
        }
    return summary
