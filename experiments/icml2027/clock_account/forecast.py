"""Matched generated clocks as inputs to the existing optimistic middle-stage fit."""

from fractions import Fraction as F
import json

from clock_device.entry import bind
import diagnostic_account as bills
from reuse_account import STAGE
import state_history as history
from state_history import evidence


def bookings(combined, clock):
    """Use only after both histories and charges have passed their existing checks."""
    receipts = evidence.boundaries(evidence.ROOT / "boundary_snapshot/evidence")
    records = json.loads(bills.read(bills.STAGE, STAGE), object_pairs_hook=bills.unique)
    room = bills._opening(STAGE)["phases"]["finalist"]["room"]
    rates = {"Combined": evidence._rate(combined), "Clock": evidence._rate(clock)}

    def verified():
        return dict(hours={"finalist": F(room, bills.HOUR)}, rates=rates,
                    clocks=evidence.residuals(records, receipts))

    fits = bind(history.analyze, inputs=verified)()["fixed"]
    return {
        name: dict(
            positions_per_second=float(rates[name]),
            **{case: {str(n): costs[n][case]["booking"] for n in (3, 4)}
               for case in ("Historical", "Illustrative")},
        )
        for name, costs in fits.items()
    }
