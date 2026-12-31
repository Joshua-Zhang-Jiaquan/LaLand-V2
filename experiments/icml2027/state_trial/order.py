"""Check load, probe, save and replay ordering separately from checkpoint I/O."""

from copy import deepcopy

import state_measure as m
from vocab_qualify.protocol import check, pin


class Order:
    def __init__(self, plan, slot, identity):
        self.spec = m._plan(plan)
        check(m._same(identity, plan["identity"]), "different observed identity")
        check(type(slot) is int and slot in (0, 1), "unknown pair slot")
        self.mode = plan["order"][slot]
        self.expected = plan["initial"]
        self.events = []
        self.record = dict(
            plan=m.digest(plan),
            mode=self.mode,
            identity=identity,
            loaded=[],
            snapshot={},
            events=self.events,
        )
        self.next = "load"

    def load(self, sha256, state):
        check(self.next == "load", "unexpected checkpoint")
        i = len(self.events)
        if i == 4:
            snap = self.record["snapshot"]
            check(
                sha256 == snap["saved"]
                and m._same(state, dict(self.events[2]["state"], gradients=None)),
                "wrong first-credit restore",
            )
            snap.update(loaded=sha256, restored=state)
        else:
            check(
                i in (0, 2)
                and sha256 == self.record["identity"]["checkpoint"]
                and m._same(state, self.expected),
                "wrong parent restore",
            )
            self.record["initial" if i == 0 else "reset"] = state
            self.record["loaded"].append(sha256)
        self.next = "update"

    def save(self, sha256):
        check(
            self.next == "save" and pin(sha256) and sha256 not in self.record["loaded"],
            "expected a fresh first-credit save",
        )
        self.record["snapshot"]["saved"] = sha256
        self.next = "update"

    def expect(self, step, traced):
        check(self.next == "update", "missing boundary observation")
        i = len(self.events)
        kind, offset = m.EVENTS[i]
        check(
            type(step) is int
            and step == self.spec["start"] + offset
            and traced is (kind == "trace"),
            "wrong step or trace",
        )
        return i, offset

    def append(self, event):
        # Only called with state_observe.assemble output.
        i, _ = self.expect(event["step"], event["kind"] == "trace")
        check(event["kind"] == m.EVENTS[i][0], "wrong update kind")
        self.events.append(event)
        self.next = {2: "load", 3: "save", 4: "load", len(m.EVENTS): "finish"}.get(i + 1, "update")

    def finish(self, teacher):
        check(
            self.next == "finish" and teacher == self.record["identity"]["teacher_state"],
            "unfinished mode or changed teacher",
        )
        self.next = "closed"
        return deepcopy(dict(self.record, teacher_after=teacher))
