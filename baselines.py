"""
baselines.py: what does the model actually beat?

An accuracy number on its own says nothing. 95.2% sounds excellent until you
learn that the tickets have five roughly equal classes, so a bot that always
guessed the largest class would score 20%. Any honest account of a classifier
has to name what it is being compared against.

Three references are computed here, on the same split and with the same
vectoriser, so the comparison is like-for-like:

  majority     always predict the most common training class
  keyword      a hand-written rule per category, the way a person would
               triage with a spreadsheet of trigger words
  tfidf + lr   logistic regression on the same features, to show that the
               choice of classifier is not what is doing the work

Run:  python3 baselines.py
"""

from __future__ import annotations

import html
import re

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from Config import TICKETS_PATH, TICKET_TEXT, CATEGORY, ROUTING

RANDOM_STATE = 42
TEST_SIZE = 0.2

# The keyword baseline: trigger words per category, written the way a human
# would write them when triaging by hand. It is deliberately simple. It is
# also the baseline that matters most, because it is what the business does
# today with a human and a spreadsheet.
KEYWORD_RULES = {
    "SIM_ACTIVATION": [
        "sim", "activate", "activation", "swap", "port", "provision",
        "register", "nin", "replacement",
    ],
    "NETWORK": [
        "network", "signal", "drop", "dropping", "bar", "4g", "3g",
        "outage", "slow", "data is extremely slow", "calls keep",
        "not connecting",
    ],
    "PAYMENT_BILLING": [
        "charged", "charge", "debited", "deduct", "deducted", "deduction",
        "recharged", "recharge", "bill", "billed", "payment",
    ],
    "REFUNDS": [
        "refund", "reverse", "reversal", "money back", "return",
        "send back", "give me back",
    ],
    "GENERAL": [
        "help", "how do i", "how can i", "complaint", "callback", "call me back",
        "question", "wetin", "abeg how",
    ],
}


def clean_text(text: str) -> str:
    return html.unescape(str(text).lower())


def load_split():
    df = pd.read_csv(TICKETS_PATH)
    df[TICKET_TEXT] = df[TICKET_TEXT].fillna("").apply(clean_text)
    df_train, df_test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[CATEGORY],
    )
    return df_train, df_test


def keyword_predict(text: str) -> str:
    """Route one ticket using the trigger-word rules.

    When several categories match, the one with the most trigger words present
    wins. Ties are broken by the order of ROUTING, so the result is
    deterministic.
    """
    lowered = text.lower()
    scores = {}
    for category, keywords in KEYWORD_RULES.items():
        hits = 0
        for keyword in keywords:
            if keyword in lowered:
                hits += 1
        scores[category] = hits

    best = max(scores.values())
    if best == 0:
        # Nothing matched. A human in this situation would treat it as general.
        return "GENERAL"
    for category in ROUTING:
        if scores[category] == best:
            return category
    return "GENERAL"


def evaluate():
    df_train, df_test = load_split()
    y_train = df_train[CATEGORY]
    y_test = df_test[CATEGORY]
    test_texts = df_test[TICKET_TEXT].tolist()

    results = []

    # 1. Majority class.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(np_ones(len(df_train)), y_train)
    y_pred = dummy.predict(np_ones(len(df_test)))
    results.append(
        {
            "model": "majority class",
            "accuracy": accuracy_score(y_test, y_pred),
            "macro_f1": f1_score(y_test, y_pred, average="macro"),
        }
    )

    # 2. Keyword rules. No fitting at all.
    y_pred = [keyword_predict(text) for text in test_texts]
    results.append(
        {
            "model": "keyword rules",
            "accuracy": accuracy_score(y_test, y_pred),
            "macro_f1": f1_score(y_test, y_pred, average="macro"),
        }
    )

    # 3. The same features with logistic regression, to separate "TF-IDF is
    #    doing the work" from "Naive Bayes is doing the work".
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(df_train[TICKET_TEXT])
    X_test = vectorizer.transform(df_test[TICKET_TEXT])

    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    results.append(
        {
            "model": "tfidf + logistic regression",
            "accuracy": accuracy_score(y_test, y_pred),
            "macro_f1": f1_score(y_test, y_pred, average="macro"),
        }
    )

    # 4. The shipped model.
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    y_pred = nb.predict(X_test)
    results.append(
        {
            "model": "tfidf + naive bayes (shipped)",
            "accuracy": accuracy_score(y_test, y_pred),
            "macro_f1": f1_score(y_test, y_pred, average="macro"),
        }
    )

    return results


def np_ones(n):
    """A ones array, without importing numpy at module scope."""
    import numpy as np

    return np.ones(n)


def main():
    print("computing baselines on the same 80/20 split as the main model...")
    print()
    results = evaluate()

    print(f"{'model':<32} {'accuracy':>9} {'macro f1':>9}")
    print("-" * 52)
    for row in results:
        print(f"{row['model']:<32} {row['accuracy']:>9.3f} {row['macro_f1']:>9.3f}")

    shipped = results[-1]
    keyword = results[1]
    print()
    print(
        f"the shipped model beats the hand-written keyword rules by "
        f"{(shipped['accuracy'] - keyword['accuracy']) * 100:.1f} points"
    )
    print(
        f"and beats always-guessing-the-largest-class by "
        f"{(shipped['accuracy'] - results[0]['accuracy']) * 100:.1f} points"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
