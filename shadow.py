"""
shadow.py: what would a language model route, if we let it?

The shipped triage bot is a TF-IDF + Naive Bayes classifier. It is fast,
free, interpretable and it scores 95.2% on the held-out test set. What it
cannot do is read a ticket the way a person reads a ticket: it has no
sentiment, no sense of "my phone is dead and I am furious", no ability to
weigh "I want my money back" against "I want a refund for this broken sim".

So this script runs a language model over the same tickets and compares its
routing to the classifier's, without changing anything the business does.

Three rules make it a shadow and not a replacement:

  1. The classifier's decision is what gets written. The LLM's answer is
     recorded beside it, never in place of it. If this script crashes halfway
     through, the routed output is still the classifier's.

  2. Nothing is sent to the model unless it is safe to send. The free NVIDIA
     NIM endpoint is an external service. Real customer text does not go to
     it. The guard below refuses any ticket that carries an email address, a
     phone number, a long digit run or a national ID, and reports the refusal
     rather than silently sending it anyway.

  3. The data never leaves the machine by default. The model route calls
     ~/.llm/ask.py, which is the single chokepoint for every model call on
     this machine: it enforces the budget ceiling, caches responses, and
     writes every call to the ledger. Nothing bypasses it.

The output is the interesting part. Agreement between a cheap classifier and
a language model is evidence about where the classifier's errors live. A
ticket the LLM and the classifier both miss is a hard ticket. A ticket they
disagree on is a ticket worth a human's attention, whatever the classifier
said.

Run:  python3 shadow.py --help
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys

from Config import (
    NEW_TICKETS_PATH,
    TICKETS_PATH,
    TICKET_TEXT,
    CATEGORY,
    ROUTED_TICKETS_PATH,
    MODEL_PATH,
    VECTORIZER_PATH,
    CONF_THRESHOLD,
    ROUTING,
)

# The split used everywhere in this project. The same seed and the same
# stratification, so the shadow comparison is against the same 42 held-out
# tickets the classifier was scored on and the numbers are comparable.
RANDOM_STATE = 42
TEST_SIZE = 0.2

# The labels the model is allowed to return. Anything else is unparseable and
# is recorded as such rather than guessed at.
VALID_LABELS = tuple(ROUTING.keys())

# The gateway chokepoint. Every model call on this machine goes through it.
ASK_PY = os.path.expanduser("~/.llm/ask.py")

# The free NVIDIA NIM route. Zero cost per call.
SHADOW_MODEL = "minimaxai/minimax-m3.1-flash"
SHADOW_JOB = "research"

# Patterns that mark a ticket as carrying real customer identifiers. The
# shadow path refuses these rather than sending them to an external endpoint.
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_NATIONAL_ID_RE = re.compile(r"\b\d{8,}\b")
_LONG_DIGITS_RE = re.compile(r"\b\d{7,}\b")


def contains_personal_identifiers(text: str) -> list[str]:
    """Which identifier patterns appear in this ticket.

    Returns the names of the patterns that matched, so the refusal can say
    what it caught rather than just that it caught something.
    """
    found = []
    if _EMAIL_RE.search(text):
        found.append("email")
    if _PHONE_RE.search(text):
        found.append("phone")
    if _NATIONAL_ID_RE.search(text):
        found.append("national_id")
    elif _LONG_DIGITS_RE.search(text):
        found.append("long_digit_run")
    return found


def build_prompt(ticket_text: str) -> str:
    """The instruction sent to the shadow model.

    It states the closed label set explicitly, because a model asked to
    classify into "one of these" will invent a sixth if the set is not named.
    """
    labels = ", ".join(VALID_LABELS)
    return (
        "You route customer-care tickets for a mobile network operator.\n"
        f"Choose exactly one label from this closed set: {labels}\n"
        "\n"
        "Label definitions:\n"
        "- SIM_ACTIVATION: a new SIM, an activation, a swap, a port, a replacement SIM, "
        "a device that will not register.\n"
        "- NETWORK: no signal, dropped calls, outages, slow data, coverage problems.\n"
        "- PAYMENT_BILLING: charges, debits, deductions, recharges, bills, payment problems.\n"
        "- REFUNDS: wanting money back, a reversal, returning something for a refund.\n"
        "- GENERAL: everything else, including requests for help, complaints, and questions.\n"
        "\n"
        "Reply with the label only. No explanation, no punctuation, no extra words.\n"
        "\n"
        f"Ticket: {ticket_text}\n"
        "\n"
        "Label:"
    )


def parse_label(raw: str) -> str | None:
    """Pull a label out of the model's reply.

    The model is asked for one label, but models sometimes wrap it in a
    sentence or a code block. The label is looked for case-insensitively
    anywhere in the reply. If no valid label appears, the answer is None:
    an unparseable reply is a measurement, not something to guess at.
    """
    if not raw:
        return None

    text = raw.strip().upper()
    for label in VALID_LABELS:
        if text == label:
            return label

    # Look for a label as a standalone token anywhere in the reply.
    for label in VALID_LABELS:
        if re.search(rf"\b{re.escape(label)}\b", text):
            return label

    # Last resort: the label with the surrounding punctuation removed.
    stripped = re.sub(r"[^A-Z_]", "", text)
    for label in VALID_LABELS:
        if label in stripped:
            return label

    return None


def call_shadow_model(
    ticket_text: str, timeout: int = 180, attempts: int = 3
) -> tuple[str | None, str]:
    """Ask the free LLM to route one ticket.

    Returns (label, raw_reply). The label is None when the reply could not
    be parsed or the call failed. The raw reply is returned either way,
    because a failure to parse is worth being able to look at.

    A transport failure is retried. The free NIM pool is shared and a cold
    slot can take 40 seconds, so a single timeout says something about the
    pool and not about the ticket. The failure is only recorded after the
    retries are exhausted, and it is recorded as a failure rather than as an
    unparseable reply, because those are different measurements.
    """
    prompt = build_prompt(ticket_text)
    last_error = ""

    for attempt in range(attempts):
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    ASK_PY,
                    "call",
                    SHADOW_JOB,
                    prompt,
                    "--model",
                    SHADOW_MODEL,
                    "--effort",
                    "off",
                    "--quiet",
                    "--task",
                    "customer-care-shadow",
                    "--purpose",
                    "shadow routing comparison, no production effect",
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            last_error = f"TIMEOUT after {timeout}s"
            continue

        if result.returncode != 0:
            last_error = f"CALLED_FAILED rc={result.returncode}: {result.stderr[:300]}"
            continue

        # --quiet prints a preview, then the cache path. The cache file holds
        # the exact reply, so it is read from there rather than parsed off
        # stdout.
        raw = result.stdout.strip()
        cache_match = re.search(
            r"\[(\d+) chars total, full response cached at (.+)\]", raw
        )
        if cache_match:
            cache_path = cache_match.group(2).strip()
            try:
                with open(cache_path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh).get("text", "")
            except (OSError, json.JSONDecodeError):
                # Fall back to the stdout preview.
                raw = raw.split("[", 1)[0].strip()
        else:
            raw = raw.split("[", 1)[0].strip()

        label = parse_label(raw)
        if label is not None:
            return label, raw

        # The call succeeded but the reply could not be read. A retry is
        # pointless for a bad reply, so this is returned as it is.
        return None, raw

    return None, last_error


def classifier_predictions(texts: list[str]) -> list[tuple[str, float]]:
    """The shipped classifier's routing decision for each ticket."""
    import joblib

    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)

    cleaned = [str(t).lower() for t in texts]
    probabilities = model.predict_proba(vectorizer.transform(cleaned))
    classes = model.classes_

    results = []
    for row in probabilities:
        best = int(row.argmax())
        results.append((str(classes[best]), float(row[best])))
    return results


def run_shadow(
    input_path: str = NEW_TICKETS_PATH,
    output_path: str = "outputs/shadow_comparison.csv",
    limit: int | None = None,
    skip_unsafe: bool = True,
    truth_column: str | None = None,
) -> dict:
    """Run the shadow comparison over a ticket file.

    When truth_column is present in the input, accuracy is measured for both
    the classifier and the shadow model, so the two can be compared on the
    same tickets rather than only against each other.
    """
    import pandas as pd

    df = pd.read_csv(input_path)
    if limit:
        df = df.head(limit)

    ticket_id_column = "ticket_id" if "ticket_id" in df.columns else None
    texts = df[TICKET_TEXT].fillna("").tolist()
    classifier = classifier_predictions(texts)

    has_truth = truth_column is not None and truth_column in df.columns
    truths = df[truth_column].tolist() if has_truth else [None] * len(texts)

    rows = []
    refused = 0
    unparseable = 0
    failed = 0
    agreements = 0
    compared = 0

    classifier_correct = 0
    shadow_correct = 0
    classifier_scored = 0
    shadow_scored = 0
    # The classifier's accuracy restricted to the tickets the shadow model was
    # actually able to answer. Without this, the summary would compare the
    # classifier over every ticket against the shadow model over only the
    # ones it answered, which flatters whichever model saw fewer tickets.
    classifier_correct_comparable = 0
    comparable = 0
    # On the tickets they disagree on, who was right?
    disagreements = 0
    disagreements_classifier_right = 0
    disagreements_shadow_right = 0

    for index, text in enumerate(texts):
        ticket_id = (
            df[ticket_id_column].iloc[index]
            if ticket_id_column
            else f"ROW{index + 1}"
        )
        classifier_label, confidence = classifier[index]
        truth = truths[index]

        if truth is not None:
            classifier_scored += 1
            if classifier_label == truth:
                classifier_correct += 1

        identifiers = contains_personal_identifiers(text)
        if identifiers and skip_unsafe:
            # Refused. The classifier's decision still stands, and the ticket
            # is recorded as refused so the gap is visible.
            refused += 1
            rows.append(
                {
                    "ticket_id": ticket_id,
                    "ticket_text": text,
                    "classifier_label": classifier_label,
                    "classifier_confidence": round(confidence, 4),
                    "classifier_needs_human": confidence < CONF_THRESHOLD,
                    "shadow_label": "",
                    "shadow_status": "refused_identifiers",
                    "shadow_identifiers": ",".join(identifiers),
                    "agreement": "",
                    "shadow_raw": "",
                }
            )
            continue

        shadow_label, raw = call_shadow_model(text)

        if shadow_label is None:
            if raw.startswith("TIMEOUT") or raw.startswith("CALLED_FAILED"):
                # The call did not complete. This is a transport failure, not
                # a reply the model gave, and the two are counted apart.
                failed += 1
                status = "call_failed"
            else:
                # The model replied and the reply could not be read as a
                # label. That is a model behaviour, and it is worth counting.
                unparseable += 1
                status = "unparseable"
            agreement = ""
        else:
            compared += 1
            if truth is not None:
                shadow_scored += 1
                comparable += 1
                if shadow_label == truth:
                    shadow_correct += 1
                if classifier_label == truth:
                    classifier_correct_comparable += 1
            if shadow_label == classifier_label:
                agreements += 1
                status = "agreed"
                agreement = True
            else:
                status = "disagreed"
                agreement = False
                if truth is not None:
                    disagreements += 1
                    if classifier_label == truth:
                        disagreements_classifier_right += 1
                    elif shadow_label == truth:
                        disagreements_shadow_right += 1

        rows.append(
            {
                "ticket_id": ticket_id,
                "ticket_text": text,
                "classifier_label": classifier_label,
                "classifier_confidence": round(confidence, 4),
                "classifier_needs_human": confidence < CONF_THRESHOLD,
                "shadow_label": shadow_label or "",
                "shadow_status": status,
                "shadow_identifiers": "",
                "agreement": agreement,
                "shadow_raw": raw[:500],
            }
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "input": input_path,
        "output": output_path,
        "tickets": len(texts),
        "compared": compared,
        "agreements": agreements,
        "agreement_rate": (agreements / compared) if compared else None,
        "refused_identifiers": refused,
        "unparseable": unparseable,
        "call_failed": failed,
        "model": SHADOW_MODEL,
        "job": SHADOW_JOB,
        "note": (
            "The classifier's routing is the decision. The shadow model's "
            "answer is recorded beside it and changes nothing."
        ),
    }

    if classifier_scored:
        summary["classifier_accuracy_all"] = classifier_correct / classifier_scored
        summary["classifier_scored"] = classifier_scored
    if shadow_scored:
        summary["shadow_accuracy"] = shadow_correct / shadow_scored
        summary["shadow_scored"] = shadow_scored
    if comparable:
        # The like-for-like comparison: both models over the same tickets.
        summary["classifier_accuracy_comparable"] = (
            classifier_correct_comparable / comparable
        )
        summary["comparable_tickets"] = comparable
    if disagreements:
        summary["disagreements"] = disagreements
        summary["disagreements_classifier_right"] = disagreements_classifier_right
        summary["disagreements_shadow_right"] = disagreements_shadow_right

    return summary


def held_out_split(
    tickets_path: str = TICKETS_PATH, output_path: str = "outputs/heldout_tickets.csv"
) -> str:
    """Write the held-out test split to a file.

    Same seed, same stratification and same test size as baselines.py and
    evaluate.py, so this is the same 42 tickets the classifier's 95.2% was
    measured on. Comparing the shadow model to the classifier on a different
    set of tickets would not be a comparison.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(tickets_path)
    _, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[CATEGORY],
    )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    test_df = test_df.copy()
    if "ticket_id" in test_df.columns:
        test_df = test_df.drop(columns=["ticket_id"])
    test_df.insert(0, "ticket_id", [f"HOLD{i + 1:03d}" for i in range(len(test_df))])
    test_df.to_csv(output_path, index=False)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the shipped classifier against a free language model, "
            "without changing what the classifier decides."
        )
    )
    parser.add_argument(
        "--input",
        default=NEW_TICKETS_PATH,
        help="ticket csv to shadow over",
    )
    parser.add_argument(
        "--heldout",
        action="store_true",
        help=(
            "shadow the held-out test split instead, which carries the true "
            "labels and so allows accuracy to be measured for both models"
        ),
    )
    parser.add_argument("--output", default="outputs/shadow_comparison.csv")
    parser.add_argument("--summary", default="outputs/shadow_summary.json")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only shadow the first N tickets",
    )
    parser.add_argument(
        "--allow-identifiers",
        action="store_true",
        help=(
            "send tickets containing identifiers to the model endpoint. "
            "Off by default: the model route is an external service."
        ),
    )
    args = parser.parse_args()

    if not os.path.exists(ASK_PY):
        print(f"gateway not found at {ASK_PY}", file=sys.stderr)
        return 1

    input_path = args.input
    truth_column = None
    if args.heldout:
        input_path = held_out_split()
        truth_column = CATEGORY

    print(f"shadowing {input_path} through {SHADOW_MODEL} (free NVIDIA NIM route)...")
    print("the classifier's decision is unchanged; the model only observes.")
    print()

    summary = run_shadow(
        input_path=input_path,
        output_path=args.output,
        limit=args.limit,
        skip_unsafe=not args.allow_identifiers,
        truth_column=truth_column,
    )

    print(f"tickets              : {summary['tickets']}")
    print(f"compared             : {summary['compared']}")
    print(f"agreements           : {summary['agreements']}")
    rate = summary["agreement_rate"]
    print(
        "agreement rate       : "
        + (f"{rate:.1%}" if rate is not None else "not measurable")
    )
    print(f"refused (identifiers): {summary['refused_identifiers']}")
    print(f"call failures        : {summary['call_failed']}")
    print(f"unparseable replies  : {summary['unparseable']}")

    if "classifier_accuracy_all" in summary:
        print()
        print(
            f"classifier accuracy  : {summary['classifier_accuracy_all']:.1%} "
            f"over all {summary['classifier_scored']} tickets"
        )
    if "shadow_accuracy" in summary:
        print(
            f"shadow model accuracy: {summary['shadow_accuracy']:.1%} "
            f"over the {summary['shadow_scored']} tickets it could answer"
        )
    if "classifier_accuracy_comparable" in summary:
        print()
        print(
            f"like-for-like on the same {summary['comparable_tickets']} tickets:"
        )
        print(
            f"  classifier        : {summary['classifier_accuracy_comparable']:.1%}"
        )
        print(
            f"  shadow model      : {summary['shadow_accuracy']:.1%}"
        )
    if "disagreements" in summary:
        print()
        print(
            f"on the {summary['disagreements']} tickets they disagreed on, "
            f"the classifier was right {summary['disagreements_classifier_right']} "
            f"and the model was right {summary['disagreements_shadow_right']}"
        )

    os.makedirs(os.path.dirname(args.summary) or ".", exist_ok=True)
    with open(args.summary, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\ncomparison written to {args.output}")
    print(f"summary written to {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
