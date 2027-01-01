"""Render the booking timeline and current reader cutoffs to standard output."""

from datetime import datetime, timezone
from . import ANCHOR, HERE, HOUR, read, current


def duration(ms):
    hours, tail = divmod(ms, HOUR)
    minutes, tail = divmod(tail, 60000)
    seconds, millis = divmod(tail, 1000)
    return f"{hours:,}:{minutes:02d}:{seconds:02d}" + (
        f".{millis:03d}" if millis else ""
    )


def render():
    state = current()
    data = read(HERE / "external.json", ANCHOR)
    policy = data["authorization"]
    transfer = state["phases"]["transfer"]
    full = datetime.fromtimestamp(state["latest_full_start_ms"] / 1000, timezone.utc)
    cuts = " ".join(state["reader_cutoffs"])
    print("# Original and temporary QR7 commitments\n")
    print(
        f"**{state['original_cards']} original cards plus {state['open_qr7_cards']} temporary QR7 cards** "
        f"were committed at the January 1 check. Transfer has **{duration(transfer['room'])}** "
        "H100-hours remaining after full reservations.\n"
    )
    print("## UTC timeline\n")
    print(
        f"Only QR7 has the additional 32-card allowance from {policy['start_utc']} "
        f"until {policy['end_utc']}. The original cap stays at 32. Both pools count queued requests. "
        "The temporary allowance leaves all phase and campaign limits unchanged.\n"
    )
    p = data["profile"]
    print(
        f"The eight-card QR7 profile ran under this allowance. It was committed from "
        f"{p['created_utc']} to {p['finished_utc']}. Its 85 billed seconds already contribute "
        "680 H100-seconds to diagnosis. It had closed before the transfer bookings.\n"
    )
    print(
        "| Created UTC | Cards before | Cards after | Reserved minutes | Sampled seconds |"
    )
    print("|---|---:|---:|---:|---:|")
    for row in data["bookings"]:
        before = row["cards_before"]
        print(
            f"| {row['created_utc']} | {before} | {before+data['cards_each']} | "
            f"{data['minutes_each']:,} | {row['sample_seconds']} |"
        )
    print(
        f"\nAll four were queued at {data['all_queued_utc']} and running at {data['all_running_utc']}. "
        f"Elapsed readings span {data['sample_from_utc']} through {data['sample_to_utc']}. "
        "None is a final bill.\n"
    )
    print(
        f"**Early release is required.** The latest full-duration start was "
        f"{full:%Y-%m-%dT%H:%M:%SZ}. All four remained queued after that instant. "
        "The authorization expires before any full runtime could finish. "
        "No release is assumed here.\n"
    )
    print("## Budget in H100-hours\n")
    print(
        "Amounts use exact hours, minutes and seconds. The [original account](../stage_account/TABLES.md) "
        f"uses F1, F2, H1 and H2 cutoffs `{cuts}` with {state['reader_holds']} reader cards held. "
        "The [booking snapshot](at_booking.json) preserves the earlier 32-card reader count. "
        "Only the four additional transfer holds use the [external observation](external.json).\n"
    )
    print(
        "| Phase | Original paid | Original holds | Additional QR7 paid | QR7 holds | Limit | Room |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, row in [*state["phases"].items(), ("**Campaign**", state["campaign"])]:
        values = " | ".join(
            duration(row[k])
            for k in (
                "original_paid",
                "original_hold",
                "qr7_paid",
                "qr7_hold",
                "limit",
                "room",
            )
        )
        print(f"| {name} | {values} |")
    print(
        "\nEach open request holds its entire duration. An authenticated terminal record replaces "
        "its hold with billed time once. This snapshot grants no training credit or dispatch authority."
    )


if __name__ == "__main__":
    render()
