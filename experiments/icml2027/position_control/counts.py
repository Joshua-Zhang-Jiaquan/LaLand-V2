"""Case-free paired counts. The original and moved copies share the target by definition."""

from collections import Counter
from signature_gate import summary
from signature_gate.core import require

SCOPES = ("all", "two", "four")
SLICES = ("total", *summary.TASKS, "first")
METRICS = (
    "target_hit",
    "complete",
    "complete_hit",
    "affine",
    "affine_hit",
    "affine_wrong",
    "lookup",
    "lookup_hit",
    "lookup_wrong",
)
COMPARE = ("target_hit", "complete", "complete_hit", "affine", "affine_hit", "lookup", "lookup_hit")
AT_MOST_ONE = ("target_hit", "complete_hit", "affine_hit", "lookup_hit")


def outcome(target_hit, complete, decisions):
    affine, lookup = decisions
    require(
        all(type(v) is bool for v in (affine, lookup, target_hit, complete))
        and (complete or not (affine or lookup)),
        "incomplete accepted proposal",
    )
    return dict(
        target_hit=target_hit,
        complete=complete,
        complete_hit=complete and target_hit,
        affine=affine,
        affine_hit=affine and target_hit,
        affine_wrong=affine and not target_hit,
        lookup=lookup,
        lookup_hit=lookup and target_hit,
        lookup_wrong=lookup and not target_hit,
    )


def blank(keys):
    return Counter({k: 0 for k in keys})


class Group:
    def __init__(self, size, bounded):
        self.documents = set()
        self.totals = blank(
            (
                "questions",
                "page_ids_changed",
                "top_ids_changed",
                "scored_top_changed",
                "complete_changed",
                "lookup_changed",
            )
        )
        self.sums = [blank(METRICS) for _ in range(size)]
        self.paired = {m: blank(("both", "win", "loss", "neither")) for m in COMPARE}
        self.bound = (
            {m: blank(("zero", "once", "multiple")) for m in AT_MOST_ONE} if bounded else {}
        )

    def add(self, doc, items, changed):
        self.documents.add(doc)
        self.totals["questions"] += 1
        self.totals.update(changed)
        for s, item in zip(self.sums, items, strict=True):
            s.update(item)
        for metric, bins in self.paired.items():
            a, b = items[0][metric], items[1][metric]
            bins[("neither", "win", "loss", "both")[2 * int(a) + int(b)]] += 1
        for metric, bins in self.bound.items():
            correct = sum(x[metric] for x in items)
            require(correct <= 1, "two correct views of a single unique-address witness")
            bins[("zero", "once", "multiple")[min(2, correct)]] += 1

    def export(self):
        return dict(
            rows=len(self.documents),
            **self.totals,
            views=self.sums,
            contrast=self.paired,
            success_counts=self.bound,
        )


class Study:
    def __init__(self):
        self.seen = 0
        self.groups = {
            scope: {key: Group(2 if scope == "two" else 4, scope != "all") for key in SLICES}
            for scope in SCOPES
        }

    def add(self, task, first, width, eligible, top, items, moved):
        require(
            task in summary.TASKS
            and bool(first) == (self.seen % 16 == 0)
            and width in (1, 2, 3, 4)
            and eligible in (0, 2, 4)
            and len(top) == len(items) == 4,
            "wrong trial population",
        )
        one, two = items[:2]
        changed = dict(
            page_ids_changed=moved,
            top_ids_changed=top[0] != top[1],
            scored_top_changed=top[0][:width] != top[1][:width],
            complete_changed=one["complete"] != two["complete"],
            lookup_changed=one["lookup"] != two["lookup"],
        )
        require(
            (not changed["lookup_changed"] or changed["complete_changed"])
            and (not changed["top_ids_changed"] or moved),
            "inconsistent shift",
        )
        if eligible:
            require(
                moved and sum(row["target_hit"] for row in items[:eligible]) <= 1,
                "invalid witness or repeated hit",
            )
        for scope in SCOPES[: 1 + eligible // 2]:
            selected = items[:2] if scope == "two" else items
            groups = self.groups[scope]
            for key in ("total", task, "first") if first else ("total", task):
                groups[key].add(self.seen // 16, selected, changed)
        self.seen += 1

    def export(self):
        require(self.seen == 16384, "incomplete training replay")
        groups = {
            scope: {key: group.export() for key, group in rows.items()}
            for scope, rows in self.groups.items()
        }
        main = groups["two"]["total"]
        diff = main["contrast"]["lookup_hit"]["win"] - main["contrast"]["lookup_hit"]["loss"]
        n = main["questions"]
        return dict(
            groups=groups, primary=dict(eligible=n, net=diff, change=diff / n if n else None)
        )
