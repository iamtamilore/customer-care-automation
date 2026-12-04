"""
evaluate.py: what should the confidence threshold actually be?

The bot shipped with a threshold of 0.55. That number was chosen by feel, and
a threshold chosen by feel is a threshold nobody can defend.

This script does three things properly:

1. Measures the accuracy/coverage trade-off across the whole threshold range.
   Coverage is the share of tickets the bot routes on its own. Accuracy is how
   often it is right when it does. A threshold of 0.0 gives 100% coverage and
   the base accuracy; a threshold of 1.0 gives near-zero coverage and near-
   perfect accuracy. The useful question is where the curve bends.

2. Selects the threshold by cross-validation on the TRAINING data only.
   Selecting it on the test set and then reporting test accuracy at that
   threshold would be fitting the threshold to the test set, which inflates
   every number in the report. So the threshold is chosen on training folds
   and only then applied to the held-out test set.

3. Reports calibration. A model whose stated confidence matches its actual
   accuracy can be trusted to abstain. One whose confidence is a lie cannot,
   and then the abstention mechanism is decoration.

Run:  python3 evaluate.py
"""

from __future__ import annotations

import html
import json
import os

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB

from Config import TICKETS_PATH, TICKET_TEXT, CATEGORY, CONF_THRESHOLD

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

# The threshold grid swept during selection.
THRESHOLD_GRID = np.round(np.arange(0.05, 1.00, 0.05), 2)

# What the auto-routed share must achieve for the threshold to be acceptable.
# This is the business rule, stated as a number: when the bot routes on its
# own, it has to be right this often.
TARGET_AUTO_ROUTED_ACCURACY = 0.98

OUTPUT_DIR = "outputs"


def clean_text(text: str) -> str:
    return html.unescape(str(text).lower())


def load_data():
    df = pd.read_csv(TICKETS_PATH)
    df[TICKET_TEXT] = df[TICKET_TEXT].fillna("").apply(clean_text)
    return df


def fit_predict(train_texts, train_labels, test_texts):
    """Fit on train, return probabilities over the test rows."""
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    model = MultinomialNB()
    model.fit(X_train, train_labels)
    probabilities = model.predict_proba(X_test)
    classes = model.classes_
    return probabilities, classes


def predictions_and_confidence(probabilities, classes):
    best_index = probabilities.argmax(axis=1)
    predicted = np.array([classes[i] for i in best_index])
    confidence = probabilities.max(axis=1)
    return predicted, confidence


def threshold_curve(y_true, predicted, confidence):
    """Accuracy and coverage at every threshold in the grid."""
    rows = []
    for threshold in THRESHOLD_GRID:
        auto = confidence >= threshold
        coverage = auto.mean()
        accuracy = (
            accuracy_score(y_true[auto], predicted[auto]) if auto.any() else float("nan")
        )
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": float(coverage),
                "auto_routed_accuracy": float(accuracy),
                "auto_routed": int(auto.sum()),
                "escalated": int((~auto).sum()),
                "errors_on_auto_routed": (
                    int((y_true[auto] != predicted[auto]).sum()) if auto.any() else 0
                ),
            }
        )
    return rows


def select_threshold(y_true, predicted, confidence):
    """The lowest threshold that clears the accuracy target.

    Lowest, because a higher threshold buys accuracy the business does not
    need at the cost of coverage the business does. If no threshold clears the
    target, the highest-coverage one is chosen and the shortfall is reported.
    """
    for row in threshold_curve(y_true, predicted, confidence):
        if (
            row["auto_routed"] > 0
            and row["auto_routed_accuracy"] >= TARGET_AUTO_ROUTED_ACCURACY
        ):
            return row["threshold"], True

    # Nothing clears the bar. Fall back to the most accurate threshold with
    # meaningful coverage, and say so.
    best = max(
        (r for r in threshold_curve(y_true, predicted, confidence) if r["auto_routed"] > 0),
        key=lambda r: (r["auto_routed_accuracy"], r["coverage"]),
    )
    return best["threshold"], False


def cross_validated_threshold(df):
    """Choose the threshold on training folds only.

    Each fold trains a fresh vectoriser and model, predicts the held-out fold,
    and the pooled out-of-fold predictions are used to pick the threshold.
    The test set is never touched here.
    """
    train_df, _ = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[CATEGORY],
    )

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    oof_true = []
    oof_pred = []
    oof_conf = []

    for train_index, val_index in skf.split(train_df, train_df[CATEGORY]):
        fold_train = train_df.iloc[train_index]
        fold_val = train_df.iloc[val_index]

        probabilities, classes = fit_predict(
            fold_train[TICKET_TEXT].tolist(),
            fold_train[CATEGORY].tolist(),
            fold_val[TICKET_TEXT].tolist(),
        )
        predicted, confidence = predictions_and_confidence(probabilities, classes)

        oof_true.extend(fold_val[CATEGORY].tolist())
        oof_pred.extend(predicted.tolist())
        oof_conf.extend(confidence.tolist())

    y_true = np.array(oof_true)
    predicted = np.array(oof_pred)
    confidence = np.array(oof_conf)

    threshold, met_target = select_threshold(y_true, predicted, confidence)
    return threshold, met_target, y_true, predicted, confidence


def calibration_report(y_true, predicted, confidence, classes):
    """How close is stated confidence to actual accuracy?"""
    rows = []
    for category in classes:
        mask = predicted == category
        if not mask.any():
            continue
        rows.append(
            {
                "category": category,
                "mean_stated_confidence": float(confidence[mask].mean()),
                "actual_accuracy": float((y_true[mask] == category).mean()),
            }
        )

    # Brier score on the confidence of the predicted class: lower is better.
    correct = (y_true == predicted).astype(float)
    brier = brier_score_loss(correct, confidence)

    # Expected calibration error over 10 confidence bins.
    bin_edges = np.linspace(0, 1, 11)
    ece = 0.0
    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if not mask.any():
            continue
        ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())

    return rows, float(brier), float(ece)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_data()

    print("selecting threshold by 5-fold cross-validation on the training split...")
    threshold, met_target, oof_true, oof_pred, oof_conf = cross_validated_threshold(df)
    if met_target:
        print(
            f"selected threshold: {threshold:.2f} "
            f"(clears {TARGET_AUTO_ROUTED_ACCURACY:.0%} auto-routed accuracy)"
        )
    else:
        print(
            f"selected threshold: {threshold:.2f} "
            f"(NO threshold reached {TARGET_AUTO_ROUTED_ACCURACY:.0%}; "
            f"best available reported instead)"
        )

    print(f"current shipped threshold: {CONF_THRESHOLD:.2f}")

    # Now apply the chosen threshold to the held-out test set, once.
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[CATEGORY],
    )
    probabilities, classes = fit_predict(
        train_df[TICKET_TEXT].tolist(),
        train_df[CATEGORY].tolist(),
        test_df[TICKET_TEXT].tolist(),
    )
    predicted, confidence = predictions_and_confidence(probabilities, classes)
    y_test = test_df[CATEGORY].values

    curve = threshold_curve(y_test, predicted, confidence)

    print()
    print("threshold trade-off on the held-out test set")
    print(f"{'thresh':>7} {'coverage':>9} {'auto acc':>9} {'errors':>7} {'escalated':>10}")
    print("-" * 46)
    for row in curve:
        acc_text = (
            f"{row['auto_routed_accuracy']:.3f}"
            if row["auto_routed"]
            else "n/a"
        )
        print(
            f"{row['threshold']:>7.2f} {row['coverage']:>9.3f} {acc_text:>9} "
            f"{row['errors_on_auto_routed']:>7} {row['escalated']:>10}"
        )

    def summarise(threshold_value):
        for row in curve:
            if abs(row["threshold"] - threshold_value) < 1e-9:
                return row
        return None

    print()
    for label, value in (("selected", threshold), ("shipped", CONF_THRESHOLD)):
        row = summarise(value)
        if row is None:
            continue
        print(
            f"{label} threshold {value:.2f}: coverage {row['coverage']:.1%}, "
            f"auto-routed accuracy {row['auto_routed_accuracy']:.1%}, "
            f"{row['errors_on_auto_routed']} errors on "
            f"{row['auto_routed']} auto-routed, "
            f"{row['escalated']} escalated"
        )

    calibration_rows, brier, ece = calibration_report(
        y_test, predicted, confidence, classes
    )
    print()
    print("calibration on the held-out test set")
    print(f"{'category':<20} {'stated conf':>12} {'actual acc':>12}")
    print("-" * 46)
    for row in calibration_rows:
        print(
            f"{row['category']:<20} {row['mean_stated_confidence']:>12.3f} "
            f"{row['actual_accuracy']:>12.3f}"
        )
    print(f"\nBrier score (lower is better): {brier:.4f}")
    print(f"Expected calibration error:     {ece:.4f}")

    results = {
        "selected_threshold": float(threshold),
        "target_auto_routed_accuracy": TARGET_AUTO_ROUTED_ACCURACY,
        "target_met": bool(met_target),
        "shipped_threshold": float(CONF_THRESHOLD),
        "curve": curve,
        "calibration": calibration_rows,
        "brier_score": brier,
        "expected_calibration_error": ece,
    }
    out_path = os.path.join(OUTPUT_DIR, "threshold_evaluation.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nresults written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
