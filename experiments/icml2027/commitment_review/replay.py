"""Recompute simultaneous reservations from rounded UTC scheduler records."""

from datetime import datetime, timezone
from fractions import Fraction

from qr7_capacity import BEGIN, END, PER_GROUP

DATE = "2026-12-31"
READERS = 4
CAP = 32
SIZE = 8
# Slot, created, finished, billed seconds, terminal state
EXTRA = (
    ("A", "14:50:59", "14:53:19", 50, "failed"),
    ("B", "14:51:08", "14:54:14", 49, "succeeded"),
    ("C", "14:54:42", "15:06:32", 580, "succeeded"),
    ("D", "14:54:52", "15:16:21", 578, "succeeded"),
    ("E", "15:08:51", "15:19:15", 168, "succeeded"),
)
# Last reader creation to first reader finish. All four overlap this interval.
BASE = ("10:26:34", "15:28:15")
JANUARY = (("F", "01:19:40", "01:22:47", 85, "succeeded"),)
JANUARY_WINDOW = ("01:10:28", "01:22:54")


def second(clock, date=DATE):
    x = datetime.fromisoformat(date + "T" + clock).replace(tzinfo=timezone.utc)
    if x.strftime("%H:%M:%S") != clock:
        raise ValueError("invalid UTC time")
    return int(x.timestamp())


def audit(extra=EXTRA, base=BASE, date=DATE):
    labels = set()
    times = []
    charge = 0
    if READERS * SIZE != CAP or not extra:
        raise ValueError("unexpected reader pool")
    for tag, start, end, run, status in extra:
        a, b = second(start, date), second(end, date)
        if not (
            second(base[0], date) <= a < b <= second(base[1], date)
            and type(run) is int
            and 0 < run <= b - a
            and status in ("succeeded", "failed")
            and tag not in labels
        ):
            raise ValueError("invalid or duplicate diagnostic")
        labels.add(tag)
        times.extend(((a, SIZE), (b, -SIZE)))
        charge += run * SIZE
    current = peak = CAP
    previous = min(times)[0]
    duration = {}
    for t, delta in sorted(times):
        if current > CAP and t > previous:
            duration[current] = duration.get(current, 0) + t - previous
        current += delta
        peak = max(peak, current)
        previous = t
    if current != CAP:
        raise ValueError("unclosed interval")
    return peak, duration, Fraction(charge, 3600)


def covered_profile(profile=JANUARY):
    """Verify the one separately authorized QR7 diagnostic."""
    date = "2027-01-01"
    peak, duration, charge = audit(profile, JANUARY_WINDOW, date)
    if (
        profile != JANUARY
        or not BEGIN <= second(profile[0][1], date) < second(profile[0][2], date) <= END
        or peak > CAP + PER_GROUP
    ):
        raise ValueError("uncovered temporary profile")
    return peak, duration, charge


def cumulative():
    """Return peak and seconds above the applicable cap, plus all billed hours."""
    left = audit()
    right = covered_profile()
    if {e[0] for e in EXTRA} & {e[0] for e in JANUARY}:
        raise ValueError("repeated diagnostic")
    return left[0], left[1], left[2] + right[2]


if __name__ == "__main__":
    peak, duration, charge = cumulative()
    print(
        "December 31 peak", peak, "seconds over cap", sum(duration.values()), duration
    )
    print("January 1 authorized QR7 profile", covered_profile()[1])
    print("all six billed H100-hours", round(float(charge), 6))
