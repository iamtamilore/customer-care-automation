"""Tests for the customer-care automation project.

The suite runs without a network, without a model endpoint and without any
customer data. The classifier is fitted on the synthetic training corpus in
memory, so the tests are fast and the artifacts on disk are never touched.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import pytest

from Config import (
    CATEGORY,
    CONF_THRESHOLD,
    ROUTING,
    TARGET_AUTO_ROUTED_ACCURACY,
    TICKET_TEXT,
    TICKETS_PATH,
)


@pytest.fixture(scope="module")
def tickets():
    df = pd.read_csv(TICKETS_PATH)
    df[TICKET_TEXT] = df[TICKET_TEXT].fillna("")
    return df


@pytest.fixture(scope="module")
def split(tickets):
    from sklearn.model_selection import train_test_split

    return train_test_split(
        tickets,
        test_size=0.2,
        random_state=42,
        stratify=tickets[CATEGORY],
    )


# --- the shipped model ---

def test_split_is_stratified(tickets, split):
    train_df, test_df = split
    # Every category should be represented on both sides of the split.
    for category in tickets[CATEGORY].unique():
        assert category in set(train_df[CATEGORY])
        assert category in set(test_df[CATEGORY])


def test_the_model_beats_the_majority_class(tickets, split):
    """The accuracy claim only means something against a reference."""
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import accuracy_score
    from sklearn.naive_bayes import MultinomialNB

    train_df, test_df = split
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_df[TICKET_TEXT].str.lower())
    X_test = vectorizer.transform(test_df[TICKET_TEXT].str.lower())

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, train_df[CATEGORY])
    dummy_accuracy = accuracy_score(test_df[CATEGORY], dummy.predict(X_test))

    model = MultinomialNB()
    model.fit(X_train, train_df[CATEGORY])
    model_accuracy = accuracy_score(test_df[CATEGORY], model.predict(X_test))

    assert model_accuracy > dummy_accuracy
    assert model_accuracy >= 0.95


def test_the_model_beats_hand_written_keyword_rules(tickets, split):
    """A hand-written rule set is the baseline that matters most.

    It is what the business does today with a person and a spreadsheet, so a
    model that cannot beat it has not earned its place.
    """
    from baselines import keyword_predict
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import accuracy_score
    from sklearn.naive_bayes import MultinomialNB

    train_df, test_df = split
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_df[TICKET_TEXT].str.lower())
    X_test = vectorizer.transform(test_df[TICKET_TEXT].str.lower())

    model = MultinomialNB()
    model.fit(X_train, train_df[CATEGORY])
    model_accuracy = accuracy_score(test_df[CATEGORY], model.predict(X_test))

    keyword_predictions = [
        keyword_predict(text) for text in test_df[TICKET_TEXT]
    ]
    keyword_accuracy = accuracy_score(test_df[CATEGORY], keyword_predictions)

    assert model_accuracy > keyword_accuracy


def test_every_predicted_category_has_a_routing_team(tickets, split):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB

    train_df, test_df = split
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_df[TICKET_TEXT].str.lower())
    X_test = vectorizer.transform(test_df[TICKET_TEXT].str.lower())

    model = MultinomialNB()
    model.fit(X_train, train_df[CATEGORY])

    for prediction in model.predict(X_test):
        assert prediction in ROUTING


# --- threshold selection ---

def test_the_threshold_clears_the_stated_business_rule(tickets, split):
    """The shipped threshold must actually meet the rule it was chosen for."""
    from evaluate import fit_predict, predictions_and_confidence

    train_df, test_df = split
    probabilities, classes = fit_predict(
        train_df[TICKET_TEXT].tolist(),
        train_df[CATEGORY].tolist(),
        test_df[TICKET_TEXT].tolist(),
    )
    predicted, confidence = predictions_and_confidence(probabilities, classes)
    y_test = test_df[CATEGORY].values

    auto = confidence >= CONF_THRESHOLD
    assert auto.any(), "the threshold must let some tickets through"
    accuracy = (y_test[auto] == predicted[auto]).mean()
    assert accuracy >= TARGET_AUTO_ROUTED_ACCURACY


def test_the_threshold_beats_the_old_untuned_value_on_coverage(tickets, split):
    """The new threshold should not cost coverage for no accuracy gain."""
    from evaluate import fit_predict, predictions_and_confidence

    train_df, test_df = split
    probabilities, classes = fit_predict(
        train_df[TICKET_TEXT].tolist(),
        train_df[CATEGORY].tolist(),
        test_df[TICKET_TEXT].tolist(),
    )
    predicted, confidence = predictions_and_confidence(probabilities, classes)
    y_test = test_df[CATEGORY].values

    new_auto = confidence >= CONF_THRESHOLD
    old_auto = confidence >= 0.55

    assert new_auto.sum() >= old_auto.sum()
    # Both thresholds should be accurate on what they auto-route.
    for mask in (new_auto, old_auto):
        if mask.any():
            accuracy = (y_test[mask] == predicted[mask]).mean()
            assert accuracy >= TARGET_AUTO_ROUTED_ACCURACY


def test_threshold_selection_never_reads_the_test_set(tickets):
    """Selecting a threshold on the test set would inflate every number.

    The selection function takes the training split only. This test asserts
    that the function it calls operates on that split and cannot see the
    held-out rows.
    """
    import inspect

    from evaluate import cross_validated_threshold

    source = inspect.getsource(cross_validated_threshold)
    assert "test_df" not in source
    # The function returns out-of-fold predictions, not test-set predictions.
    assert "fit_predict(" in source
    assert "skf.split" in source


def test_selecting_a_threshold_prefers_coverage_when_the_target_is_met():
    from evaluate import select_threshold
    import numpy as np

    # Three tickets are routed correctly, one is wrong but the model is
    # unsure about it. The threshold should sit just above that unsure
    # ticket's confidence, so coverage is as high as the rule allows.
    y_true = np.array(["A", "A", "B", "B"])
    predicted = np.array(["A", "A", "B", "A"])  # the last one is wrong
    confidence = np.array([0.95, 0.92, 0.45, 0.35])

    threshold, met = select_threshold(y_true, predicted, confidence)
    assert met is True
    # 0.40 is the lowest threshold in the grid that excludes the 0.35
    # confidence ticket, which is the one the model gets wrong.
    assert threshold == 0.40


def test_selecting_a_threshold_reports_when_the_target_is_unreachable():
    from evaluate import select_threshold
    import numpy as np

    y_true = np.array(["A", "B"])
    predicted = np.array(["B", "A"])  # always wrong
    confidence = np.array([0.99, 0.98])

    threshold, met = select_threshold(y_true, predicted, confidence)
    assert met is False


# --- baselines ---

def test_the_keyword_baseline_returns_a_valid_label():
    from baselines import keyword_predict

    assert keyword_predict("my sim is not activating") in ROUTING
    assert keyword_predict("") in ROUTING
    assert keyword_predict("something entirely unrelated to any list") in ROUTING


# --- feedback loop ---

def test_recording_a_correction_appends_to_the_log(tmp_path):
    from feedback import load_corrections, record_correction

    path = str(tmp_path / "feedback.csv")
    record_correction(
        ticket_id="T1",
        ticket_text="text",
        predicted_category="NETWORK",
        corrected_category="SIM_ACTIVATION",
        confidence=0.9,
        reviewer="tester",
        path=path,
    )
    record_correction(
        ticket_id="T2",
        ticket_text="text",
        predicted_category="REFUNDS",
        corrected_category="REFUNDS",
        confidence=0.8,
        reviewer="tester",
        path=path,
    )

    corrections = load_corrections(path)
    assert len(corrections) == 2
    assert corrections[0]["ticket_id"] == "T1"
    assert corrections[0]["corrected_category"] == "SIM_ACTIVATION"


def test_a_missing_feedback_log_is_an_empty_log_not_an_error(tmp_path):
    from feedback import load_corrections

    assert load_corrections(str(tmp_path / "does_not_exist.csv")) == []


def test_corrections_to_escalated_tickets_do_not_count_against_the_model():
    """A ticket the bot already escalated was never going to be routed by it."""
    from feedback import correction_rate

    routed = [
        {"ticket_id": "T1", "needs_human_review": "False"},
        {"ticket_id": "T2", "needs_human_review": "True"},
    ]
    corrections = [{"ticket_id": "T2"}]

    # T2 was escalated, so only T1 counts, and it was not corrected.
    assert correction_rate(corrections, routed) == 0.0


def test_corrections_to_auto_routed_tickets_do_count():
    from feedback import correction_rate

    routed = [
        {"ticket_id": "T1", "needs_human_review": "False"},
        {"ticket_id": "T2", "needs_human_review": "False"},
    ]
    corrections = [{"ticket_id": "T2"}]

    assert correction_rate(corrections, routed) == 0.5


def test_a_correction_rate_over_no_tickets_is_not_a_rate():
    from feedback import correction_rate

    assert correction_rate([], []) is None


def test_the_retraining_trigger_fires_on_a_high_overturn_rate():
    from feedback import retraining_trigger

    routed = [
        {"ticket_id": f"T{i}", "needs_human_review": "False"} for i in range(20)
    ]
    corrections = [{"ticket_id": f"T{i}"} for i in range(12)]

    trigger = retraining_trigger(corrections, routed)
    assert trigger["retraining_recommended"] is True
    assert trigger["reasons"]
    assert trigger["overturned"] == 12
    assert trigger["auto_routed"] == 20


def test_the_retraining_trigger_stays_quiet_on_a_low_overturn_rate():
    from feedback import retraining_trigger

    routed = [
        {"ticket_id": f"T{i}", "needs_human_review": "False"} for i in range(20)
    ]
    corrections = [{"ticket_id": "T1"}]

    trigger = retraining_trigger(corrections, routed)
    assert trigger["retraining_recommended"] is False


def test_the_retraining_trigger_stays_quiet_on_too_few_corrections():
    """Ten overturned tickets is not a trend."""
    from feedback import retraining_trigger

    routed = [
        {"ticket_id": f"T{i}", "needs_human_review": "False"} for i in range(20)
    ]
    corrections = [{"ticket_id": f"T{i}"} for i in range(5)]

    trigger = retraining_trigger(corrections, routed)
    assert trigger["retraining_recommended"] is False


def test_a_high_overturn_rate_on_too_few_tickets_does_not_trigger():
    """A 100% overturn rate on two tickets is two tickets, not a trend."""
    from feedback import retraining_trigger

    routed = [
        {"ticket_id": f"T{i}", "needs_human_review": "False"} for i in range(2)
    ]
    corrections = [{"ticket_id": "T0"}, {"ticket_id": "T1"}]

    trigger = retraining_trigger(corrections, routed)
    assert trigger["correction_rate"] == 1.0
    assert trigger["retraining_recommended"] is False


# --- drift detection ---

def test_psi_is_zero_for_an_unchanged_distribution():
    from drift import population_stability_index

    distribution = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
    assert population_stability_index(distribution, distribution) == pytest.approx(
        0.0, abs=1e-9
    )


def test_psi_is_large_for_a_shifted_distribution():
    from drift import population_stability_index

    reference = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
    shifted = {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}
    assert population_stability_index(reference, shifted) > 0.25


def test_psi_detects_a_vanished_category():
    """A category that stops appearing must not be averaged away."""
    from drift import population_stability_index

    reference = {"A": 0.5, "B": 0.5}
    current = {"A": 1.0}
    assert population_stability_index(reference, current) > 0.25


def test_the_unseen_word_rate_counts_words_the_model_has_never_seen():
    from drift import unseen_word_rate
    from collections import Counter

    vocabulary = Counter({"sim": 3, "network": 2})
    rate = unseen_word_rate(["sim network quantum", "sim sim"], vocabulary)
    # One unseen word out of five.
    assert rate == pytest.approx(0.2)


def test_drift_is_not_reported_on_too_few_tickets(tmp_path, tickets):
    """Five tickets cannot establish a distribution."""
    from drift import analyse

    small = tickets.head(5)
    path = str(tmp_path / "small.csv")
    small.to_csv(path, index=False)

    report = analyse(path, TICKETS_PATH)
    assert "skipped" in report
    assert report["drift_detected"] is False


def test_drift_is_reported_when_the_category_mix_shifts(tmp_path, tickets):
    from drift import analyse

    shifted = tickets.copy()
    shifted["predicted_category"] = "REFUNDS"
    shifted["confidence"] = 0.9
    path = str(tmp_path / "shifted.csv")
    shifted.to_csv(path, index=False)

    report = analyse(path, TICKETS_PATH)
    assert report["drift_detected"] is True
    names = [check["name"] for check in report["checks"]]
    assert "prediction mix" in names


def test_drift_is_not_reported_for_an_unchanged_batch(tmp_path, tickets):
    """A batch drawn from the training distribution must not trip the alarm."""
    from drift import analyse

    stable = tickets.copy()
    stable["predicted_category"] = stable[CATEGORY]
    stable["confidence"] = 0.9
    path = str(tmp_path / "stable.csv")
    stable.to_csv(path, index=False)

    report = analyse(path, TICKETS_PATH)
    assert report["drift_detected"] is False


# --- shadow path ---

def test_the_shadow_guard_catches_a_phone_number():
    from shadow import contains_personal_identifiers

    found = contains_personal_identifiers("call me on 08076423536 about my sim")
    assert "phone" in found


def test_the_shadow_guard_catches_an_email():
    from shadow import contains_personal_identifiers

    found = contains_personal_identifiers("email me at ada@example.com please")
    assert "email" in found


def test_the_shadow_guard_passes_a_clean_ticket():
    from shadow import contains_personal_identifiers

    assert contains_personal_identifiers("my sim is not connecting") == []


def test_the_shadow_label_parser_accepts_a_plain_label():
    from shadow import parse_label

    assert parse_label("NETWORK") == "NETWORK"
    assert parse_label("  REFUNDS  ") == "REFUNDS"


def test_the_shadow_label_parser_accepts_a_label_in_a_sentence():
    from shadow import parse_label

    assert parse_label("The correct label is SIM_ACTIVATION.") == "SIM_ACTIVATION"


def test_the_shadow_label_parser_refuses_to_guess():
    """An unreadable reply is a measurement, not something to guess at."""
    from shadow import parse_label

    assert parse_label("I am not sure what to say here") is None
    assert parse_label("") is None
    assert parse_label("PAYMENT") is None


def test_the_shadow_prompt_names_the_closed_label_set():
    """A model asked to pick from an unnamed set will invent one."""
    from shadow import build_prompt, VALID_LABELS

    prompt = build_prompt("my sim is broken")
    for label in VALID_LABELS:
        assert label in prompt


def test_the_shadow_never_overrides_the_classifier(tmp_path):
    """The classifier's decision is what gets written, whatever the model says."""
    from shadow import run_shadow

    # A ticket with a phone number is refused by the guard, so the model is
    # never called and the classifier's label stands alone.
    frame = pd.DataFrame(
        {
            "ticket_id": ["S1"],
            TICKET_TEXT: ["call 08076423536 my sim is broken"],
        }
    )
    path = str(tmp_path / "shadow.csv")
    frame.to_csv(path, index=False)

    summary = run_shadow(
        input_path=path,
        output_path=str(tmp_path / "out.csv"),
        skip_unsafe=True,
    )

    assert summary["refused_identifiers"] == 1
    assert summary["compared"] == 0
