"""
feedback.py: the loop that closes when a human disagrees.

The bot abstains when it is unsure. That only helps if someone is actually
checking the escalated tickets, and their corrections are only useful if they
are recorded. Without a feedback store, the human review is a dead end: the
corrections go into a person's head and are lost.

This module is the write side of that loop:

  record_correction()   a reviewer says the bot was wrong, and says what the
                        right answer was
  load_corrections()    read the correction log back
  correction_rate()     what share of routed tickets the reviewers overturned
  retraining_trigger()  should the model be retrained

The correction log is append-only CSV. It is deliberately simple: it has to
survive being opened in a spreadsheet by whoever does the morning triage, and
it has to be readable by the next person who picks this up.

Run:  python3 feedback.py --help
"""

from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime

from Config import FEEDBACK_PATH

CORRECTION_FIELDS = [
    "ticket_id",
    "ticket_text",
    "predicted_category",
    "corrected_category",
    "confidence",
    "reviewer",
    "corrected_at",
]

# When the share of reviewed tickets the reviewers overturn passes this line,
# the model is wrong often enough that the labelling is the problem, not the
# reviewer. Retrain before adding more of the same kind of data.
RETRAIN_CORRECTION_RATE = 0.15

# Below this many corrections the rate is not worth acting on. Ten overturned
# tickets is ten data points, not a trend.
MIN_CORRECTIONS_FOR_TRIGGER = 10


def record_correction(
    ticket_id: str,
    ticket_text: str,
    predicted_category: str,
    corrected_category: str,
    confidence: float | None = None,
    reviewer: str = "",
    corrected_at: str | None = None,
    path: str = FEEDBACK_PATH,
) -> None:
    """Append one reviewer correction to the log.

    Nothing is overwritten. The log is the record of what the model got wrong,
    and a correction that gets silently replaced is a correction that never
    happened.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    exists = os.path.exists(path) and os.path.getsize(path) > 0

    row = {
        "ticket_id": ticket_id,
        "ticket_text": ticket_text,
        "predicted_category": predicted_category,
        "corrected_category": corrected_category,
        "confidence": "" if confidence is None else f"{float(confidence):.4f}",
        "reviewer": reviewer,
        "corrected_at": corrected_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CORRECTION_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def load_corrections(path: str = FEEDBACK_PATH) -> list[dict]:
    """Read the correction log. A missing log is an empty log, not an error."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []

    rows = []
    with open(path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    return rows


def correction_rate(corrections: list[dict], routed_tickets: list[dict]) -> float | None:
    """Share of auto-routed tickets that a reviewer overturned.

    Only auto-routed tickets count. A ticket the bot already escalated was
    never going to be routed by it, so overturning it is not a model error.

    Returns None when there is nothing to measure, because a rate over zero
    samples is not a rate.
    """
    stats = correction_stats(corrections, routed_tickets)
    if not stats["auto_routed"]:
        return None
    return stats["overturned"] / stats["auto_routed"]


def correction_stats(corrections: list[dict], routed_tickets: list[dict]) -> dict:
    """The counts behind the rate.

    The overturned count and the auto-routed count come from the same
    population, so a trigger that uses one can safely use the other.
    """
    auto_routed = [
        ticket
        for ticket in routed_tickets
        if not str(ticket.get("needs_human_review", "")).lower() in ("true", "1")
    ]
    overturned_ids = {correction.get("ticket_id") for correction in corrections}
    overturned = sum(
        1 for ticket in auto_routed if ticket.get("ticket_id") in overturned_ids
    )
    return {
        "auto_routed": len(auto_routed),
        "overturned": overturned,
        "total_corrections": len(corrections),
    }


def retraining_trigger(
    corrections: list[dict], routed_tickets: list[dict]
) -> dict:
    """Should the model be retrained?

    Two independent reasons trigger it:

      overturn rate   reviewers are overturning the model too often. Both the
                      rate and the number of overturns have to clear their
                      bar, because a 100% overturn rate on two tickets is
                      not a trend, it is two tickets.
      new volume      enough corrected labels have accumulated to be worth
                      training on

    The second one matters because a correction log with 40 examples is a
    training set, not just a complaint list.
    """
    stats = correction_stats(corrections, routed_tickets)
    auto_routed = stats["auto_routed"]
    overturned = stats["overturned"]
    total = stats["total_corrections"]

    rate = (overturned / auto_routed) if auto_routed else None

    reasons = []
    if (
        rate is not None
        and rate >= RETRAIN_CORRECTION_RATE
        and overturned >= MIN_CORRECTIONS_FOR_TRIGGER
    ):
        reasons.append(
            f"reviewers overturned {rate:.1%} of auto-routed tickets "
            f"({overturned} of {auto_routed}), at or above the "
            f"{RETRAIN_CORRECTION_RATE:.0%} trigger"
        )
    if total >= 50:
        reasons.append(
            f"{total} corrected labels collected, enough to retrain on"
        )

    return {
        "retraining_recommended": bool(reasons),
        "reasons": reasons,
        "correction_rate": rate,
        "total_corrections": total,
        "overturned": overturned,
        "auto_routed": auto_routed,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Record and review human corrections to the triage bot."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    record = sub.add_parser("record", help="record one correction")
    record.add_argument("--ticket-id", required=True)
    record.add_argument("--ticket-text", default="")
    record.add_argument("--predicted-category", required=True)
    record.add_argument("--corrected-category", required=True)
    record.add_argument("--confidence", type=float, default=None)
    record.add_argument("--reviewer", default="")

    report = sub.add_parser("report", help="show the correction summary")
    report.add_argument("--routed", default="outputs/routed_tickets.csv")

    args = parser.parse_args()

    if args.command == "record":
        record_correction(
            ticket_id=args.ticket_id,
            ticket_text=args.ticket_text,
            predicted_category=args.predicted_category,
            corrected_category=args.corrected_category,
            confidence=args.confidence,
            reviewer=args.reviewer,
        )
        print(f"recorded correction for {args.ticket_id}")
        return 0

    corrections = load_corrections()
    routed = []
    if os.path.exists(args.routed):
        with open(args.routed, "r", newline="", encoding="utf-8") as fh:
            routed = list(csv.DictReader(fh))

    trigger = retraining_trigger(corrections, routed)
    print(f"corrections logged     : {trigger['total_corrections']}")
    rate = trigger["correction_rate"]
    print(
        "overturn rate          : "
        + (f"{rate:.1%}" if rate is not None else "not measurable yet")
    )
    print(f"retraining recommended : {trigger['retraining_recommended']}")
    for reason in trigger["reasons"]:
        print(f"  - {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
