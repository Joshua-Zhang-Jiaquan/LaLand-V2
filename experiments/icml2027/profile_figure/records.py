"""Extract only the early 65K profile from four immutable public aggregates."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = {
    "window_gain/evidence/windows-8954.json":
        "265930be031514f44965585f6d3216d227d5397de3d0b21a4828a59b27101d98",
    "donor_65/coverage.json":
        "54704a1a5316e1926acee2998e79fa137b757efe151f732b710dde34f99a27db",
    "continuity/exposure.json":
        "d46d3f2c6c3ad75951a41ec10cef2678f91aafd468f7980e505bf4479e936f59",
    "activity_phase/summary.json":
        "1de115c4b9fef62a31708d7be3dbcb6fce54ef499513bbed763a4de3e445bfed",
}
READERS = ("F1", "F2", "H1", "H2")
LANGUAGES = ("english", "chinese")


def check(ok, error):
    if not ok:
        raise ValueError(error)


def pinned(raw, digest):
    check(hashlib.sha256(raw).hexdigest() == digest, "Source digest mismatch")
    return json.loads(raw)


def inputs():
    return tuple(pinned((ROOT / name).read_bytes(), pin) for name, pin in SOURCES.items())


def fields(d, **expected):
    for key, value in expected.items():
        check(key in d and type(d[key]) is type(value) and d[key] == value, f"Unexpected {key}")


def close(x, y):
    check(math.isclose(x, y, rel_tol=0, abs_tol=1e-12), "Aggregate arithmetic mismatch")


def interval(entry):
    low, high = entry["ci95"]
    check(math.isfinite(low) and low <= entry["mean"] <= high and math.isfinite(high),
          "Invalid confidence interval")
    return low, high


def coverage(donor, panel):
    fields(donor, panel="constructed", split="development", suffix=panel["suffix"])
    domains = donor["domains"]
    check(domains.keys() == set(LANGUAGES), "Unexpected coverage languages")
    for d in domains.values():
        fields(d, rows=20, complete65=0)
        check(d["local"] + d["crossing"] + d["extends"] == d["rows"]
              and d["complete4"] == d["extends"]
              and d["remote_targets"] == d["extends"] * panel["suffix"],
              "Inconsistent ending-member coverage")
    fields(domains["chinese"], extends=2, crossing=0)
    fields(domains["english"], extends=0, crossing=1)
    count = sum(d["extends"] for d in domains.values())
    check(count == 2 and sum(d["rows"] for d in domains.values()) == panel["documents"],
          "Incorrect panel denominator")
    return count


def continuity(exposure, window):
    fields(exposure, version=1, scope="cycle four, per reader, training metadata only",
           prefix_basis="Supplied completed step range. No execution logs checked.")
    p = exposure["realized_prefix"]
    fields(p, first_step=8835, last_step=window["step"], width=window["cap"],
           end_cursor=window["positions"], plain_rows=1440, synthetic_rows=480)
    fields(p, physical_positions=(p["plain_rows"] + p["synthetic_rows"]) * p["width"],
           plain_ce_tokens=p["plain_rows"] * p["width"])
    eligible = p["by_minimum_prior_tokens"]["4096"]
    fields(eligible, rows_ending_with_continuation=461, final_256_ce_tokens=121543)
    close(eligible["fraction_final_256_ce"], eligible["final_256_ce_tokens"] / (256*p["plain_rows"]))
    return p["plain_rows"], eligible["rows_ending_with_continuation"]


def losses(nll, name):
    short, full, gain = (nll[f"{name}_{key}"] for key in ("4k", "full", "gain"))
    for entry in short, full, gain:
        domains = entry["by_domain"]
        check(domains.keys() == set(LANGUAGES), "Unexpected NLL languages")
        close(entry["mean"], sum(domains.values()) / 2)
    for lang in LANGUAGES:
        close(gain["by_domain"][lang], short["by_domain"][lang] - full["by_domain"][lang])
    close(gain["mean"], short["mean"] - full["mean"])
    low, high = interval(gain)
    check(-0.08 <= low and high < 0, "Loss bars or direction outside figure scope")
    return dict(nll_4k=short["mean"], nll_65k=full["mean"], gain_4k_minus_65k=gain["mean"],
                gain_ci95_low=low, gain_ci95_high=high)


def activity(a, profile):
    fields(profile, measured=100)
    fields(a["clock"], profile_updates=profile["measured"], excluded_eval=1)
    close(a["clock"]["profile_end_busy_pct"], 100 * profile["mean_gpu_busy"])
    fields(a, eligible_updates=99, updates_sampled=99)
    end = a["matched_endpoint_pct"]
    periodic = a["equal_update_periodic_pct"]
    close(end, a["clock"]["selected_end_busy_pct"])
    delta = a["endpoint_minus_periodic_pp"]
    fields(delta, updates=a["updates_sampled"], valid_draws=4000)
    close(delta["mean"], end - periodic)
    low, high = interval(delta)
    check(0 < periodic < end <= 100, "Unexpected activity pair")
    return dict(matched_updates=a["updates_sampled"], periodic_pct=periodic,
                update_end_pct=end, end_minus_periodic_pp=delta["mean"],
                activity_ci95_low_pp=low, activity_ci95_high_pp=high)


def records(window, donor, exposure, telemetry):
    fields(window, version="cycle-four-window-gain-v1", split="development",
           seed=42, step=8954, cap=65536, positions=4757120000)
    result = window["results"]
    fields(result, draws=10000, seed=42,
           contrasts="positive favors left or longer, loss in nats per target, accuracy in fractions")
    panel = result["constructed"]
    fields(panel, cap=window["cap"], documents=40, suffix=256)
    count = coverage(donor, panel)
    plain, extended = continuity(exposure, window)
    fields(telemetry, scope="training_telemetry", seed=42, bootstrap_draws=4000, block_updates=10)
    arms = telemetry["stages"][str(window["cap"])]["arms"]
    readers = window["readers"]
    check(arms.keys() == readers.keys() == set(READERS), "Unexpected reader roster")
    check(len({r["checkpoint"] for r in readers.values()}) == len(READERS)
          and len({r["corpus"] for r in readers.values()}) == 1, "Inconsistent checkpoints")
    rows = []
    for name in READERS:
        r = readers[name]
        fields(r, blocked=None)
        rows.append(dict(
            reader=name, step=window["step"], seed=window["seed"], positions=window["positions"],
            split=window["split"], panel=donor["panel"], cap=panel["cap"],
            panel_rows=panel["documents"], suffix_tokens=panel["suffix"],
            ending_members_past_4k=count, paired_draws=result["draws"],
            **losses(panel["metrics"]["nll"], name),
            **activity(arms[name], r["profile"]),
            training_metadata_plain_rows=plain,
            training_metadata_rows_ending_with_4096_prior=extended,
            checkpoint_sha256=r["checkpoint"],
        ))
    return rows
