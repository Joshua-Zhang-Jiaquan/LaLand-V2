"""Verify the ordinary-text posting study with public aggregate arithmetic only."""

import json
import math
from .report import ARMS, SCREENS, DIGEST, need, sha256, load as synthetic_load

PIN = "67274caa87f44aa7c33afa6636108585552612b5991b69e7f3ce6c5b70bf6b55"
CODE = "a53f9aadd59488df5ef655c827f7ac5eacfaec0d0c9d3dfed036afe07c6f5ba9"
SAME = {"key", "room", "eligible", "ambiguous", "far"}
MARGINS = {"lexical", "protected", "support", "joint"}


def _paired(p, n, d):
    need(
        p["n"] == n
        and all(type(p[k]) is int and 0 <= p[k] <= n for k in ("gains", "losses", "ties"))
        and p["ties"] + p["gains"] + p["losses"] == n
        and p["gains"] - p["losses"] == d
    )
    if not n:
        need(p["delta"] is None and p["ci95"] is None and not p["valid_draws"])
    else:
        lo, hi = p["ci95"]
        need(p["delta"] == d / n and -1 <= lo <= hi <= 1 and 0 < p["valid_draws"] <= 10000)


def _aggregate(group, denom):
    need(group["queries"] == denom == 8 * group["documents"] and tuple(group["arms"]) == ARMS)
    baseline = group["arms"]["P0R0"]["counts"]
    for arm, record in group["arms"].items():
        c = record["counts"]
        need(
            all(type(x) is int and 0 <= x <= denom for x in c.values())
            and record["rates"] == {k: v / denom for k, v in c.items()}
            and all(c[k] == baseline[k] for k in SAME)
        )
        need(
            c["wrong_full"] + c["exact"] == c["full"]
            and c["accepted_exact"] <= min(c["accepted"], c["exact"])
            and c["wrong_ambiguous"] <= min(c["wrong_full"], c["ambiguous"])
            and c["accepted"] <= c["full"]
            and c["changed_joint"] <= c["changed"]
            and c["changed_protected"] <= c["changed"]
            and c["support"] <= c["protected"] <= c["eligible"]
            and c["lexical"] <= c["four"] <= c["first"]
            and max(c["far"], c["ambiguous"], c["lexical"], c["joint"]) <= c["eligible"]
            and c["eligible"] <= c["room"] <= c["key"]
            and abs(c["lexical"] - c["joint"]) <= c["accepted"]
        )
        for k, q in record["given_eligible"].items():
            if not c["eligible"]:
                need(q is None)
            else:
                num = q * c["eligible"]
                need(
                    math.isclose(num, round(num), abs_tol=1e-10)
                    and 0 <= round(num) <= min(c[k], c["eligible"])
                    and (k not in MARGINS or round(num) == c[k])
                )
        if arm == "P0R0":
            need(c["changed"] == 0)


def verify(doc):
    s = doc["source"]
    need(
        sha256(json.dumps(s, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == CODE
        and s["synthetic"] == DIGEST
        and s["language_model"] is False
        and s["eligible_for_nomination"] is False
        and s["split"] == "development"
    )
    r = doc["results"]
    need(r["draws"] == 10000 and r["seed"] == 20261230 and set(r["lengths"]) == {"4096", "16384"})
    delta = {}
    for length, stats in r["lengths"].items():
        overall = stats["overall"]
        by_domain = stats["domains"]
        _aggregate(overall, 2048)
        need(set(by_domain) == {"english", "chinese", "math", "qa"})
        for g in by_domain.values():
            _aggregate(g, 512)
        before = overall["arms"]["P0R0"]["counts"]
        for arm, rec in overall["arms"].items():
            w = doc["work"][length][arm]
            need(
                w["queries"] == 2048
                and w["lexical_bytes"] == 2048 * (2 << 20)
                and w["bridge_bytes"] == 2048 * (6 << 20)
                and w["verification_pairs"] == 81 * w["candidates"] * int(arm[-1])
            )
            after = rec["counts"]
            for k in before:
                need(after[k] == sum(g["arms"][arm]["counts"][k] for g in by_domain.values()))
            if arm == "P0R0":
                continue
            stats_arm = stats["contrasts"][arm]
            for k, p in stats_arm["all"].items():
                _paired(p, 2048, after[k] - before[k])
                need(
                    p["valid_draws"] == 10000
                    and p["gains"] <= min(after[k], 2048 - before[k])
                    and p["losses"] <= min(before[k], 2048 - after[k])
                )
                if k in MARGINS:
                    _paired(
                        stats_arm["given_eligible"][k], before["eligible"], after[k] - before[k]
                    )
        delta[length] = stats["contrasts"]["P1R0"]["all"]["four"]["delta"]
    p = r["primary"]
    need(p == r["lengths"]["16384"]["contrasts"]["P1R0"]["all"]["lexical"])
    gain = p["ci95"][0] > 0
    keeps = min(delta.values()) >= 0
    need(
        r["decision"]
        == dict(
            positive_lower_bound=gain,
            four_deltas=delta,
            no_four_decline=keeps,
            replay_justified=gain and keeps,
        )
    )
    return gain and keeps


def load():
    synthetic_load()
    raw = (SCREENS / "phrase-natural.json").read_bytes()
    need(sha256(raw).hexdigest() == PIN)
    result = json.loads(raw)
    verify(result)
    return result


if __name__ == "__main__":
    print("Replay justified under the fixed rule", verify(load()))
