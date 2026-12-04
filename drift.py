"""
drift.py: does the world still look like the training data?

A classifier trained on last quarter's tickets will keep reporting a
comfortable accuracy long after the language has moved on. New products, new
promotions, new outage wording, new scam patterns. None of that changes the
model file on disk, and none of it shows up in the accuracy score until
someone has already routed the wrong tickets.

So the deployed pipeline watches for drift instead of waiting for the score to
fall. Three signals, all computable without labels:

  input drift    the incoming tickets look different from the training
                 tickets. Measured as the share of words that never appeared
                 in training, and as the length distribution.

  prediction drift  the mix of predicted categories has moved away from the
                 mix the model was trained on. Measured with population
                 stability index, the standard way to compare a served
                 distribution against a reference one.

  confidence drift   the model's own confidence has fallen. A model that is
                 less sure than it used to be is telling you something, even
                 if you cannot score it because you do not have labels yet.

None of these require a human label, which is the point. Drift is visible
before the accuracy does.

Run:  python3 drift.py --help
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
from collections import Counter

import pandas as pd

from Config import (
    TICKETS_PATH,
    TICKET_TEXT,
    CATEGORY,
    ROUTED_TICKETS_PATH,
    DRIFT_REPORT_PATH,
    MODEL_PATH,
    VECTORIZER_PATH,
)

# The share of a ticket's words that the model has never seen before.
# The reference is the training corpus, so a high value means the incoming
# language is unlike anything the model was built on.
UNSEEN_WORD_DRIFT_LIMIT = 0.25

# Population stability index. Below 0.10 the distribution has not moved. Above
# 0.25 it has moved enough to act on.
PSI_STABLE = 0.10
PSI_SIGNIFICANT = 0.25

# A drop in mean confidence of this much, relative to the model's own
# confidence on the training data, is worth flagging. The reference is the
# model itself, not an absolute number: a threshold picked out of the air is
# not a measurement.
CONFIDENCE_DROP_LIMIT = 0.05

# The minimum number of incoming tickets before drift is reported at all.
# Five tickets cannot establish a distribution.
MIN_TICKETS_FOR_DRIFT = 30

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def clean_text(text: str) -> str:
    return html.unescape(str(text).lower())


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(clean_text(text))


def training_reference(path: str = TICKETS_PATH) -> dict:
    """The reference distribution the model was built on."""
    df = pd.read_csv(path)
    texts = df[TICKET_TEXT].fillna("").tolist()
    labels = df[CATEGORY].tolist()

    vocabulary = Counter()
    lengths = []
    for text in texts:
        tokens = tokenize(text)
        vocabulary.update(tokens)
        lengths.append(len(tokens))

    label_counts = Counter(labels)
    total = sum(label_counts.values())
    label_distribution = {
        label: count / total for label, count in label_counts.items()
    }

    return {
        "vocabulary": vocabulary,
        "mean_length": sum(lengths) / len(lengths) if lengths else 0.0,
        "label_distribution": label_distribution,
        "n_training": len(texts),
    }


def unseen_word_rate(texts: list[str], vocabulary: Counter) -> float:
    """Share of incoming words that never appeared in the training data."""
    total_words = 0
    unseen_words = 0
    for text in texts:
        for token in tokenize(text):
            total_words += 1
            if token not in vocabulary:
                unseen_words += 1
    if total_words == 0:
        return 0.0
    return unseen_words / total_words


def population_stability_index(reference: dict, current: dict) -> float:
    """PSI between two categorical distributions.

    PSI is computed per category, comparing each category's share in the
    current data against its share in the reference data:

        PSI = sum over categories of (current - reference) * ln(current/reference)

    Binning is not used here. Binning is for continuous variables, where the
    value has to be cut into buckets before it can be compared. A category mix
    already has its buckets: the categories are the buckets. Binning five
    categories that all sit at 0.20 collapses them onto a single boundary and
    compares the wrong thing.

    A category that is absent from the current data gets a floor of 1e-6
    rather than being dropped, because "this category stopped appearing" is
    exactly the kind of change PSI exists to catch.
    """
    labels = list(reference.keys())
    if not labels:
        return 0.0

    psi = 0.0
    for label in labels:
        ref_share = reference.get(label, 0.0) or 1e-6
        cur_share = current.get(label, 0.0) or 1e-6
        psi += (cur_share - ref_share) * (math.log(cur_share) - math.log(ref_share))
    return psi


def reference_confidence(
    reference_path: str = TICKETS_PATH,
    model_path: str = MODEL_PATH,
    vectorizer_path: str = VECTORIZER_PATH,
) -> float | None:
    """The model's own mean confidence on the training data.

    This is the baseline the incoming confidence is compared against. If the
    artifacts are not available, None is returned and the confidence check is
    skipped rather than measured against a made-up floor.
    """
    if not (os.path.exists(model_path) and os.path.exists(vectorizer_path)):
        return None

    try:
        import joblib

        vectorizer = joblib.load(vectorizer_path)
        model = joblib.load(model_path)
    except Exception:
        return None

    df = pd.read_csv(reference_path)
    texts = df[TICKET_TEXT].fillna("").tolist()
    try:
        features = vectorizer.transform(texts)
        probabilities = model.predict_proba(features)
    except Exception:
        return None

    return float(probabilities.max(axis=1).mean())


def analyse(
    incoming_path: str = ROUTED_TICKETS_PATH,
    reference_path: str = TICKETS_PATH,
) -> dict:
    """Run every drift check and return the report."""
    reference = training_reference(reference_path)

    df = pd.read_csv(incoming_path)
    texts = df[TICKET_TEXT].fillna("").tolist() if TICKET_TEXT in df.columns else []

    report = {
        "n_incoming": len(df),
        "n_training": reference["n_training"],
        "checks": [],
        "drift_detected": False,
    }

    if len(df) < MIN_TICKETS_FOR_DRIFT:
        report["skipped"] = (
            f"only {len(df)} incoming tickets, need at least "
            f"{MIN_TICKETS_FOR_DRIFT} to establish a distribution"
        )
        report["drift_detected"] = False
        return report

    # 1. Input drift.
    unseen_rate = unseen_word_rate(texts, reference["vocabulary"])
    incoming_lengths = [len(tokenize(text)) for text in texts]
    mean_length = (
        sum(incoming_lengths) / len(incoming_lengths) if incoming_lengths else 0.0
    )
    length_ratio = (
        mean_length / reference["mean_length"] if reference["mean_length"] else 1.0
    )

    input_status = "ok"
    if unseen_rate > UNSEEN_WORD_DRIFT_LIMIT:
        input_status = "drift"
    report["checks"].append(
        {
            "name": "input vocabulary",
            "metric": "unseen_word_rate",
            "value": unseen_rate,
            "limit": UNSEEN_WORD_DRIFT_LIMIT,
            "status": input_status,
            "detail": (
                f"{unseen_rate:.1%} of incoming words were never seen in "
                f"training (limit {UNSEEN_WORD_DRIFT_LIMIT:.0%})"
            ),
        }
    )

    length_status = "ok"
    if length_ratio > 1.5 or length_ratio < 0.67:
        length_status = "drift"
    report["checks"].append(
        {
            "name": "input length",
            "metric": "mean_length_ratio",
            "value": length_ratio,
            "limit": 1.5,
            "status": length_status,
            "detail": (
                f"incoming tickets average {mean_length:.1f} words against "
                f"{reference['mean_length']:.1f} in training "
                f"(ratio {length_ratio:.2f})"
            ),
        }
    )

    # 2. Prediction drift, if the routed file has predictions.
    if "predicted_category" in df.columns:
        predicted_counts = Counter(df["predicted_category"].tolist())
        total = sum(predicted_counts.values())
        current_distribution = {
            label: count / total for label, count in predicted_counts.items()
        }
        psi = population_stability_index(
            reference["label_distribution"], current_distribution
        )
        if psi >= PSI_SIGNIFICANT:
            psi_status = "drift"
        elif psi >= PSI_STABLE:
            psi_status = "watch"
        else:
            psi_status = "ok"

        report["checks"].append(
            {
                "name": "prediction mix",
                "metric": "population_stability_index",
                "value": psi,
                "limit": PSI_STABLE,
                "status": psi_status,
                "detail": (
                    f"PSI {psi:.3f} against the training category mix "
                    f"(stable below {PSI_STABLE:.2f}, significant above "
                    f"{PSI_SIGNIFICANT:.2f})"
                ),
            }
        )

        # The single biggest shift, which is more actionable than the PSI
        # number on its own.
        shifts = []
        for label, ref_share in reference["label_distribution"].items():
            cur_share = current_distribution.get(label, 0.0)
            shifts.append((abs(cur_share - ref_share), label, ref_share, cur_share))
        shifts.sort(reverse=True)
        biggest = shifts[0] if shifts else None
        if biggest and biggest[0] > 0.10:
            report["checks"].append(
                {
                    "name": "largest category shift",
                    "metric": "share_change",
                    "value": biggest[0],
                    "limit": 0.10,
                    "status": "drift",
                    "detail": (
                        f"{biggest[1]}: {biggest[2]:.1%} in training, "
                        f"{biggest[3]:.1%} now (change {biggest[3] - biggest[2]:+.1%})"
                    ),
                }
            )

    # 3. Confidence drift.
    if "confidence" in df.columns:
        confidences = pd.to_numeric(df["confidence"], errors="coerce").dropna()
        if not confidences.empty:
            mean_confidence = float(confidences.mean())
            reference = reference_confidence(reference_path)

            if reference is None:
                # No usable reference, so there is nothing to measure against.
                # Saying "no drift" here would be inventing a baseline.
                report["checks"].append(
                    {
                        "name": "model confidence",
                        "metric": "mean_confidence",
                        "value": mean_confidence,
                        "limit": None,
                        "status": "skipped",
                        "detail": (
                            f"mean confidence {mean_confidence:.3f}; no model "
                            f"artifacts available to establish a reference"
                        ),
                    }
                )
            else:
                drop = reference - mean_confidence
                status = "ok" if drop <= CONFIDENCE_DROP_LIMIT else "drift"
                report["checks"].append(
                    {
                        "name": "model confidence",
                        "metric": "mean_confidence",
                        "value": mean_confidence,
                        "limit": CONFIDENCE_DROP_LIMIT,
                        "status": status,
                        "detail": (
                            f"mean confidence {mean_confidence:.3f} against "
                            f"{reference:.3f} on the training data "
                            f"(drop {drop:+.3f}, tolerance "
                            f"{CONFIDENCE_DROP_LIMIT:.2f})"
                        ),
                    }
                )

    report["drift_detected"] = any(
        check["status"] == "drift" for check in report["checks"]
    )
    report["watch"] = any(check["status"] == "watch" for check in report["checks"])
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Check whether incoming tickets still look like the training data."
    )
    parser.add_argument("--incoming", default=ROUTED_TICKETS_PATH)
    parser.add_argument("--reference", default=TICKETS_PATH)
    parser.add_argument("--output", default=DRIFT_REPORT_PATH)
    args = parser.parse_args()

    report = analyse(args.incoming, args.reference)

    print(f"incoming tickets : {report['n_incoming']}")
    print(f"training tickets : {report['n_training']}")
    if "skipped" in report:
        print(f"skipped: {report['skipped']}")
        return 0

    print()
    for check in report["checks"]:
        print(f"[{check['status'].upper():<6}] {check['name']}: {check['detail']}")

    print()
    if report["drift_detected"]:
        print("DRIFT DETECTED. The model is seeing data unlike its training set.")
        print("Retrain, or collect corrections and retrain on them.")
    elif report.get("watch"):
        print("No drift, but something moved enough to watch.")
    else:
        print("No drift detected.")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
