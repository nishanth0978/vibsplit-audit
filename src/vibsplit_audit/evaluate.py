"""Partition recordings, fit the model, and produce a replayable audit."""

from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import Run, validate_runs
from .features import FEATURES, Windows, window_runs


@dataclass(frozen=True)
class Holdout:
    machines: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    runs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Partition:
    train: list[Run]
    test: list[Run]
    excluded: list[Run]


_GROUPS = ("run_id", "machine", "condition")
_MIN_SCORE = 0.60
_MIN_RUN_AGREEMENT = 2 / 3
_MAX_OUTSIDE_FRACTION = 0.25
MAX_WINDOW_SIZE = 65_536
MAX_WINDOWS = 50_000
MAX_WINDOW_SAMPLES = 150_000_000
MAX_WINDOW_CLASS_SCORES = 2_000_000


def _group_ids(runs: list[Run], field: str) -> set[str]:
    return {getattr(run, field) for run in runs}


def partition_runs(runs: list[Run], holdout: Holdout) -> Partition:
    """For combined holdouts, test the intersection and exclude partial matches."""
    selected = {
        field: set(values) for field, values in zip(
            _GROUPS, (holdout.runs, holdout.machines, holdout.conditions), strict=True
        ) if values
    }
    if not selected or (holdout.runs and len(selected) > 1):
        raise ValueError("choose run IDs, machines, conditions, or machines and conditions")
    for field, values in selected.items():
        unknown = values - _group_ids(runs, field)
        if unknown:
            raise ValueError(f"unknown {field} holdout values: {', '.join(sorted(unknown))}")
    split = Partition([], [], [])
    for run in runs:
        matches = [getattr(run, field) in values for field, values in selected.items()]
        if all(matches):
            split.test.append(run)
        elif any(matches):
            split.excluded.append(run)
        else:
            split.train.append(run)
    if not split.train or not split.test:
        raise ValueError("the holdout must leave at least one run on each side")
    for field, values in selected.items():
        missing = values - _group_ids(split.test, field)
        if missing:
            raise ValueError(f"{field} values absent from the test intersection: {', '.join(sorted(missing))}")
    for field in {"run_id", *selected}:
        if _group_ids(split.train, field) & _group_ids(split.test, field):
            raise ValueError(f"train and test overlap on protected field {field}")
    train_labels = _group_ids(split.train, "label")
    test_labels = _group_ids(split.test, "label")
    if train_labels != test_labels or len(train_labels) < 2:
        raise ValueError(
            "train and test must share the same two or more labels "
            f"(train {sorted(train_labels)}, test {sorted(test_labels)})"
        )
    return split


def fit_classifier(train: Windows) -> Pipeline:
    """The scaler and classifier see training rows only."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    _, run_index, counts = np.unique(train.run_ids, return_inverse=True, return_counts=True)
    inverse_counts = 1.0 / counts[run_index]
    model.fit(
        train.features, train.labels,
        classifier__sample_weight=inverse_counts / inverse_counts.mean(),
    )
    return model


def _metrics(truth: np.ndarray, predictions: np.ndarray, classes: np.ndarray) -> dict:
    matrix = confusion_matrix(truth, predictions, labels=classes)
    support = matrix.sum(axis=1)
    recall = np.divide(matrix.diagonal(), support, where=support > 0, out=np.zeros(len(classes)))
    return {
        "items": int(len(truth)),
        "accuracy": float(np.mean(truth == predictions)),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1": float(f1_score(truth, predictions, labels=classes, average="macro", zero_division=0)),
        "confusion_matrix_true_rows": matrix.tolist(),
    }


def _grouped_scores(train: Windows, test: Windows, test_runs: list[Run]) -> dict:
    model = fit_classifier(train)
    scaler = model.named_steps["scaler"]
    classes = model.classes_
    probabilities = model.predict_proba(test.features)
    window_predictions = classes[probabilities.argmax(axis=1)]
    below = test.features < train.features.min(axis=0)
    above = test.features > train.features.max(axis=0)
    outside = (below | above).any(axis=1)
    run_results = []
    # Each recording contributes one prediction regardless of duration.
    for run in test_runs:
        indices = test.run_ids == run.run_id
        scores = probabilities[indices].mean(axis=0)
        prediction = str(classes[scores.argmax()])
        agreement = float(np.mean(window_predictions[indices] == prediction))
        outside_fraction = float(outside[indices].mean())
        flags = []
        if scores.max() < _MIN_SCORE:
            flags.append("low_mean_class_score")
        if agreement < _MIN_RUN_AGREEMENT:
            flags.append("window_disagreement")
        if outside_fraction > _MAX_OUTSIDE_FRACTION:
            flags.append("outside_training_feature_ranges")
        run_results.append({
            "run_id": run.run_id, "actual": run.label, "predicted": prediction,
            "windows": int(indices.sum()), "scores_in_class_order": scores.tolist(),
            "window_agreement": agreement, "outside_training_fraction": outside_fraction,
            "review_flags": flags,
        })
    actual = np.array([row["actual"] for row in run_results])
    predicted = np.array([row["predicted"] for row in run_results])
    unflagged = np.array([not row["review_flags"] for row in run_results])
    _, first_window = np.unique(train.run_ids, return_index=True)
    labels, counts = np.unique(train.labels[first_window], return_counts=True)
    majority_class = str(labels[counts.argmax()])
    return {
        "class_order": classes.tolist(),
        "window_metrics": _metrics(test.labels, window_predictions, classes),
        "run_metrics": _metrics(actual, predicted, classes),
        "run_majority_baseline": {
            "class": majority_class,
            "metrics": _metrics(actual, np.full_like(actual, majority_class, dtype=classes.dtype), classes),
        },
        "review": {
            "minimum_mean_class_score": _MIN_SCORE,
            "minimum_window_agreement": _MIN_RUN_AGREEMENT,
            "maximum_outside_training_fraction": _MAX_OUTSIDE_FRACTION,
            "unflagged_runs": int(unflagged.sum()),
            "unflagged_accuracy": float(np.mean(actual[unflagged] == predicted[unflagged]))
            if unflagged.any() else None,
        },
        "run_predictions": run_results,
        "coefficients_in_feature_order": model.named_steps["classifier"].coef_.tolist(),
        "intercepts": model.named_steps["classifier"].intercept_.tolist(),
        "coefficient_class_order": classes.tolist() if len(classes) > 2 else classes[1:].tolist(),
        "preprocessing": {
            "fit_partition": "train",
            "scaler_fit_windows": int(scaler.n_samples_seen_),
            "mean_in_feature_order": scaler.mean_.tolist(),
            "scale_in_feature_order": scaler.scale_.tolist(),
            "min_in_feature_order": train.features.min(axis=0).tolist(),
            "max_in_feature_order": train.features.max(axis=0).tolist(),
        },
    }


def _raw_overlap(train: Windows, test: Windows, size: int) -> int:
    """Count test windows sharing raw sample indices with a train window of the same run."""
    overlap_count = 0
    for run_id in np.intersect1d(train.run_ids, test.run_ids):
        train_starts = np.sort(train.starts[train.run_ids == run_id])
        test_starts = test.starts[test.run_ids == run_id]
        previous = np.searchsorted(train_starts, test_starts + size, side="left") - 1
        overlap_count += int(np.sum((previous >= 0) & (train_starts[previous] + size > test_starts)))
    return overlap_count


def _leakage_demo(grouped_train: Windows, grouped_test: Windows, size: int, seed: int) -> dict:
    pool = Windows(
        np.vstack((grouped_train.features, grouped_test.features)),
        np.concatenate((grouped_train.labels, grouped_test.labels)),
        np.concatenate((grouped_train.run_ids, grouped_test.run_ids)),
        np.concatenate((grouped_train.starts, grouped_test.starts)),
    )
    warning = "Invalid for generalization: random windows mix recordings across partitions."
    train_index, test_index = train_test_split(
        np.arange(len(pool.labels)), test_size=len(grouped_test.labels), random_state=seed,
        stratify=pool.labels,
    )
    train, test = pool.take(train_index), pool.take(test_index)
    if not np.array_equal(np.unique(train.labels), np.unique(test.labels)):
        return {"status": "skipped", "reason": "random split does not cover all classes", "warning": warning}
    model = fit_classifier(train)
    shared_runs = np.intersect1d(train.run_ids, test.run_ids)
    return {
        "status": "leakage_demonstration_only",
        "warning": warning,
        "class_order": model.classes_.tolist(),
        "seed": seed,
        "train_windows": len(train_index),
        "test_windows": len(test_index),
        "shared_run_ids": shared_runs.tolist(),
        "test_windows_with_overlapping_train_samples": _raw_overlap(train, test, size),
        "random_window_metrics": _metrics(test.labels, model.predict(test.features), model.classes_),
    }


def _manifest(runs: list[Run]) -> list[dict]:
    return [
        {"run_id": run.run_id, "machine": run.machine, "condition": run.condition,
         "label": run.label, "samples": int(run.samples.size)}
        for run in runs
    ]


def evaluate(
    runs: list[Run], holdout: Holdout, *, size: int, hop: int, seed: int, source: str,
    compare: bool = False,
) -> dict:
    if not 32 <= size <= MAX_WINDOW_SIZE or not 1 <= hop <= size:
        raise ValueError(f"require 32 <= window <= {MAX_WINDOW_SIZE} and 1 <= hop <= window")
    runs = sorted(runs, key=lambda run: run.run_id)
    rate = validate_runs(runs, size)
    split = partition_runs(runs, holdout)
    eligible = split.train + split.test
    count = sum(1 + (run.samples.size - size) // hop for run in eligible)
    class_count = len(_group_ids(split.train, "label"))
    if (count > MAX_WINDOWS or count * size > MAX_WINDOW_SAMPLES
            or count * class_count > MAX_WINDOW_CLASS_SCORES):
        raise ValueError("window workload exceeds the evaluation limits; increase --hop or use fewer recordings")
    train = window_runs(split.train, size, hop)
    test = window_runs(split.test, size, hop)
    grouped = _grouped_scores(train, test, split.test)
    grouped.update({
        "train": _manifest(split.train), "test": _manifest(split.test),
        "excluded": _manifest(split.excluded),
        "train_windows": len(train.labels), "test_windows": len(test.labels),
        "test_windows_with_overlapping_train_samples": _raw_overlap(train, test, size),
        "shared_ids": {
            field: sorted(_group_ids(split.train, field) & _group_ids(split.test, field))
            for field in _GROUPS
        },
    })
    report = {
        "schema_version": 1,
        "source": source,
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        "seed": seed, "window_samples": size, "hop_samples": hop, "sample_rate_hz": rate,
        "features": list(FEATURES),
        "holdout": {
            "run_ids": list(holdout.runs), "machines": list(holdout.machines),
            "conditions": list(holdout.conditions),
        },
        "model": "StandardScaler + LogisticRegression with equal total classifier weight per run",
        "grouped_evaluation": grouped,
    }
    if compare:
        report["random_window_leakage_demo"] = _leakage_demo(train, test, size, seed)
    return report
