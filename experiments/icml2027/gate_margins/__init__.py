"""Summarize the registered domain margins. This module cannot authorize a job."""

from math import isfinite

DOMAINS = ("english", "chinese", "math", "qa")
WIDTHS = {8834: 16384, 10882: 65536, 11394: 131072, 11650: 262144, 11778: 524288}
EXTRA = {10882, 11650}
RETRIEVAL = DOMAINS[:2]


def check(value, reason):
    if not value:
        raise ValueError(reason)


def number(x):
    return type(x) in (int, float) and isfinite(x) and x >= 0


def margins(panel, refs):
    """Positive slack passes. Equality also passes. Retain every failing component."""
    check(
        refs
        and panel["split"] == "development"
        and panel["decoder"] == "ar"
        and panel["retrieve"] is True
        and panel["world"] == 8
        and set(panel["domains"]) == set(DOMAINS),
        "wrong panel",
    )
    check(
        len(panel["trials"]) == 40
        and all(row["domain"] in RETRIEVAL for row in panel["trials"]),
        "retrieval membership",
    )
    deficits = []
    score = {}
    for d in DOMAINS:
        previous = {s: r["domains"][d]["short"]["nll"] for s, r in refs.items()}
        check(all(number(x) for x in previous.values()), "bad reference loss")
        tight = min(previous, key=previous.get)
        cap = previous[tight] * 1.02
        values = panel["domains"][d]
        short = values["short"]["nll"]
        long = values["long"]["nll"]
        check(number(short) and number(long), "nonfinite loss")
        if short > cap:
            deficits.append(d + ".short")
        item = dict(
            reference=tight,
            reference_nll=previous[tight],
            short=short,
            limit=cap,
            room=cap - short,
            native16=long,
        )
        if d in RETRIEVAL:
            trials = [row for row in panel["trials"] if row["domain"] == d]
            check(
                len(trials) == 20 and len({r["id"] for r in trials}) == 20,
                "missing trials",
            )
            for k in (
                "region_hit",
                "candidate_hit",
                "shortlist_hit",
                "hit",
                "exact",
                "removed",
            ):
                check(
                    all(r[k] in (0, 1) for r in trials)
                    and values[k] == sum(r[k] for r in trials),
                    "bad trial count",
                )
                item[k] = int(values[k])
            gaps = [r["gap"] for r in trials]
            check(
                all(
                    type(g) is int and g > (262144 if panel["span"] == 524288 else 0)
                    for g in gaps
                ),
                "gap too small",
            )
            net = item["exact"] - item["removed"]
            check(
                net == values["net"] and min(gaps) == values["min_gap"],
                "wrong retrieval aggregate",
            )
            item.update(
                net=net,
                min_gap=min(gaps),
                region_room=item["region_hit"] - 14,
                net_room=net - 2,
            )
            if item["region_room"] < 0:
                deficits.append(d + ".region")
            if item["net_room"] < 0:
                deficits.append(d + ".net")
        score[d] = item
    return dict(
        domains=score, failed=deficits, passed=not deficits, width=panel["span"]
    )


def explain(panel, probe, refs, leaf):
    step = leaf["step"]
    check(
        step in WIDTHS
        and panel["span"] == WIDTHS[step]
        and set(refs) == {s for s in WIDTHS if s < step}
        and all(
            v["span"] == WIDTHS[s]
            and v["split"] == "development"
            and v["decoder"] == "ar"
            for s, v in refs.items()
        ),
        "wrong references",
    )
    primary = margins(panel, refs)
    check(primary["passed"] is leaf["primary"], "primary replay")
    extra = None
    if step in EXTRA and primary["passed"]:
        check(probe is not None and probe["span"] == 131072, "missing second check")
        extra = margins(probe, refs)
    else:
        check(probe is None, "unexpected second check")
    check(
        (None if extra is None else extra["passed"]) is leaf["probe_131072"],
        "probe replay",
    )
    passed = primary["passed"] and (extra is None or extra["passed"])
    check(passed is leaf["passed"] is panel["promotion"], "wrong promotion")
    return dict(step=step, passed=passed, primary=primary, extra=extra)
