"""Check the published inventory and recompute three separate priority allocations."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PINS = {
    "parent_lengths/opportunities.json": "aafa27aadbe5ae9ed1736f363f6042d73a0081fa5d9067200c3559d71ba04ae2",
    "parent_lengths/placement.json": "528a5ef2eb8bfa60778a6abb96d7a5c8529789874aa672a2a9ddc89595623dc2",
    "parent_lengths/supply.json": "5ea93d0bb9ac793d5675b41da049dda511cad520d3c97274b08376bb5b9880fa",
    "continuity/exposure.json": "d46d3f2c6c3ad75951a41ec10cef2678f91aafd468f7980e505bf4479e936f59",
}
WIDTHS = ("524288", "262144", "131072", "65536")
DOMAINS = ("en", "math", "qa", "zh")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def fields(record, **expected):
    for key, value in expected.items():
        check(type(record.get(key)) is type(value) and record[key] == value, f"Unexpected {key}")


def pinned(raw, digest):
    check(sha256(raw).hexdigest() == digest, "Changed aggregate")
    return json.loads(raw)


def inputs():
    return tuple(pinned((ROOT / key).read_bytes(), pin) for key, pin in PINS.items())


def provenance(inventory, placement, supply, exposure):
    fields(inventory, admitted_groups=540, split="ordinary training", training_packets=110)
    fields(inventory["inputs"], prior=PINS["continuity/exposure.json"])
    fields(placement, metadata_only=True, matched_endpoints=inventory["total"]["plain_rows"],
           source=PINS["parent_lengths/opportunities.json"])
    fields(supply, groups=inventory["admitted_groups"], projected_columns=["length"])
    for name in ("opportunities.json", "placement.json"):
        check(supply["inputs"]["prior"][name] == PINS["parent_lengths/"+name], "Stale source")
    for key in ("index", "provenance", "builder"):
        check(inventory["inputs"][key] == supply["inputs"][key], "Different source index")
    fields(exposure, scope="cycle four, per reader, training metadata only", version=1)
    check(exposure["scheduled_including_prefix"].keys() == set(WIDTHS), "Wrong schedule")
    check(inventory["by_domain"].keys() == supply["by_domain"].keys() == set(DOMAINS),
          "Unexpected domains")
    for groups in ("by_width", "by_domain"):
        fields(inventory["total"], plain_rows=sum(x["plain_rows"] for x in inventory[groups].values()))
    sizes = supply["sizes"]
    fields(sizes, rows=sizes["within_limits"] + sizes["over_limit"] + sizes["too_short"])
    for key, value in sizes.items():
        check(sum(d["sizes"][key] for d in supply["by_domain"].values()) == value,
              "Inconsistent size partitions")


def assignments(inventory, placement, supply):
    """In each scenario use a record at most once within its domain, widest stage first."""
    totals = {w: dict(parent=0, tail=0, other=0) for w in WIDTHS}
    for d in DOMAINS:
        used = dict(parent=0, tail=0, other=0)
        previous = used.copy()
        for w in WIDTHS:
            table = supply["by_domain"][d]["windows"][w]
            slots = table["slots"]
            full = inventory["by_domain"][d]["parent"]["windows"][w]["members"]
            tail = inventory["by_domain"][d]["tail"]["windows"][w]["members"]
            other = table["raw"] - full
            fields(table, ordinary=full, other_ceiling=other)
            for view, eligible in (("parent", full), ("tail", tail), ("other", other)):
                check(eligible >= previous[view] and slots >= 0, "Non-nested capacity")
                previous[view] = eligible
                count = min(slots, eligible - used[view])
                if view == "other":
                    fields(table, widest_first_ceiling=count, minimum_shortfall=slots-count)
                else:
                    row = placement["placement"][view]["domains"][d][w]
                    fields(row, eligible=eligible, already_reserved=used[view], plain_slots=slots,
                           distinct_rows=count, positions=count*int(w))
                totals[w][view] += count
                used[view] += count
    return totals


def windows(inventory, view, w):
    """A threshold counts qualifying members. A complete window counts a disjoint span."""
    row = inventory["total"][view]["windows"][w]
    check(row["complete"] >= row["members"] >= 0, "Window count below member count")
    fields(row, capacity=int(w)*row["complete"])
    check(row["capacity"] <= inventory["total"][view]["positions"], "Excess window capacity")
    for groups in ("by_domain", "by_width"):
        for key, value in row.items():
            check(value == sum(r[view]["windows"][w][key] for r in inventory[groups].values()),
                  "Window totals disagree")
    return row


def records(inventory, placement, supply, exposure):
    provenance(inventory, placement, supply, exposure)
    fills = assignments(inventory, placement, supply)
    rows = []
    for w in WIDTHS:
        width = int(w)
        stage = exposure["scheduled_including_prefix"][w]
        taken = inventory["by_width"][w]["taken"]
        slots = stage["plain_rows"]
        whole = stage["single_member_plain_rows"]
        fields(stage, width=width, plain_ce_tokens=width*slots)
        fields(taken, positions=stage["plain_ce_tokens"])
        fields(taken["windows"][w], members=whole, complete=whole)
        fields(inventory["by_width"][w], plain_rows=slots)
        used = windows(inventory, "taken", w)
        parent = windows(inventory, "parent", w)
        tail = windows(inventory, "tail", w)
        ceiling = supply["windows"][w]
        for key, value in ceiling.items():
            check(value == sum(x["windows"][w][key] for x in supply["by_domain"].values()),
                  "Source ceilings disagree")
        fields(ceiling, ordinary=parent["members"], slots=slots, widest_first_ceiling=fills[w]["other"])
        for view in ("parent", "tail"):
            allocation = placement["placement"][view]["totals"][w]
            fields(allocation, distinct_rows=fills[w][view], plain_slots=slots,
                   positions=fills[w][view]*width)
        prior = stage["by_minimum_prior_tokens"]["262144"]
        strict = taken["targets_past_262144"]
        # The inclusive and strict counts are independently reported. At this threshold
        # exactly two members have any qualifying target and both hold a full suffix.
        fields(prior, plain_ce_tokens=strict+taken["sources_with_256_after_262144"],
               members_with_continuation=taken["sources_with_256_after_262144"],
               disjoint_continuations=taken["disjoint_256_after_262144"],
               rows_ending_with_continuation=0)
        check(isclose(prior["fraction_plain_ce"], prior["plain_ce_tokens"]/taken["positions"]),
              "Wrong history denominator")
        rows.append(dict(
            width_tokens=width, ordinary_rows=slots, intact_rows=whole,
            ordinary_targets=taken["positions"], targets_ge_262144=prior["plain_ce_tokens"],
            targets_gt_262144=strict, fraction_gt_262144=strict/taken["positions"],
            members_with_256_gt_262144=taken["sources_with_256_after_262144"],
            rows_with_256_gt_262144=prior["rows_with_continuation"],
            disjoint_256_spans_gt_262144=taken["disjoint_256_after_262144"],
            rows_ending_with_256_gt_262144=0,
            all_stages_packed_windows=used["complete"], all_stages_packed_members=used["members"],
            selected_windows=parent["complete"], selected_records=parent["members"],
            a_selected_fills=fills[w]["parent"], a_fraction=fills[w]["parent"]/slots,
            groups_size_qualified=ceiling["raw"], other_records_ceiling=ceiling["other_ceiling"],
            b_other_fills_ceiling=fills[w]["other"], b_fraction_ceiling=fills[w]["other"]/slots,
            suffix_only_windows=tail["complete"], suffix_only_records=tail["members"],
            suffix_only_fills=fills[w]["tail"],
        ))
    for key in ("targets_past_262144", "disjoint_256_after_262144", "sources_with_256_after_262144"):
        check(inventory["total"]["taken"][key] == inventory["by_width"]["524288"]["taken"][key],
              "Unexpected strict-history contribution at shorter widths")
    fields(supply["by_domain"]["math"]["windows"]["524288"], raw=4, ordinary=4)
    fields(rows[0], ordinary_rows=1536, intact_rows=0, selected_records=4, a_selected_fills=4,
           other_records_ceiling=0, members_with_256_gt_262144=2, rows_with_256_gt_262144=2)
    return rows
