"""Verify the sparse continuation estimates using only published aggregates."""
import argparse
from hashlib import sha256
from math import isclose, isfinite, log
from pathlib import Path

from remote_endpoint import geometry
from remote_endpoint.table import load, read

SOURCE = "fafb4781809b22d609156bfe9491625212d00adaf46b5e02966bb81e24290335"
HERE = Path(__file__).resolve().parent
SCOPES = dict(all=10240, first=320, later=9920)
WIDTHS = {"neural262": "262K", "neural524": "524K"}
LABELS = {
    "over_base": "Neural base",
    "over_buffer": "Buffer only",
    "swap": "Exchanged dynamic",
    "over_full": "Full index",
    "over_static": "Equal blend",
    "full_length": "Buffer minus full index",
    "full_swap": "Exchanged full minus full index",
}


def require(ok):
    if not ok:
        raise ValueError("inconsistent sparse continuation record")


def close(v, w):
    require(isclose(v, w, abs_tol=2e-12, rel_tol=1e-12))


def verify(r):
    ref = load(SOURCE)
    require((r["version"], r["step"], r["arm"], r["seed"], r["split"], r["population"]) ==
            ("remote-length-v1", 11778, "F2", 42, "development", "constructed"))
    require(r["geometry"] == geometry() and r["receipt"] == ref["receipt"]
            and r["evidence"] == SOURCE
            and r["archive_implementation"] == ref["binding"]["implementation"]
            and r["plan"] == sha256((HERE / "DESIGN.md").read_bytes()).hexdigest())
    m, obs = r["metrics"], r["observations"]
    require((m["parents"], m["pairs"], m["targets"], m["draws"], m["seed"]) ==
            (40, 20, 10240, 10000, 42))
    require(m["cluster_counts"] == {"en": 10, "zh": 10}
            and m["scope_targets"] == SCOPES and set(obs) == set(SCOPES))
    close(r["nats_per_recipient_target_bound"], log(2) / 256)
    for scope, n in SCOPES.items():
        o = obs[scope]
        require(o["targets"] == n and set(o) == set(obs["all"])
                and all(type(v) is int and 0 <= v <= n for v in o.values()))
        require(o["correct_remote"] <= o["active_remote"] <= o["active"]
                and o["exchanged_correct_remote"] <= o["exchanged_active_remote"])
    require(all(v == obs["first"][k] + obs["later"][k] for k, v in obs["all"].items()))
    audit = m["audit"]
    close(audit["prefix_regret_cap"], log(2))
    require(0 <= audit["max_prefix_regret"] <= log(2) + 2e-12)
    require(all(0 <= audit[f"max_{key}_error"] <= 2e-12
                for key in ("blind", "dynamic", "prefix", "static")))
    require(set(m["scores"]) == set(WIDTHS))
    for name, scores in m["scores"].items():
        require(set(scores) == set(SCOPES))
        for scope, terms in scores.items():
            require(set(terms) == set(LABELS))
            for key, z in terms.items():
                a, b = z["ci95"]
                require(isfinite(a) and isfinite(b) and a <= b)
                domain = z["by_domain"]
                close(z["mean"], (domain["en"] + domain["zh"]) / 2)
                if scope == "all":
                    close(z["mean"], (scores["first"][key]["mean"]
                          + 31 * scores["later"][key]["mean"]) / 32)
            close(terms["over_buffer"]["mean"] - terms["over_full"]["mean"],
                  terms["full_length"]["mean"])
            for risk, key in (("recipient_risk", "over_buffer"),
                              ("full_recipient_risk", "full_length")):
                row = m[risk][name][scope]
                close(row["mean_increase"], -terms[key]["mean"])
                require(0 <= row["regressions"] <= row["recipients"] == 40)
                close(row["max_positive_increase"], max(0.0, row["max_increase"]))
                require(0 <= row["mean_positive_increase"] <= row["max_positive_increase"])
                if risk == "recipient_risk" and scope == "all":
                    require(row["max_increase"] <= log(2) / 256 + 2e-12)
    x = m["scores"]["neural262"]["all"]
    useful = all(x[k]["ci95"][0] > 0 for k in ("over_buffer", "swap"))
    adaptive = useful and all(x[k]["ci95"][0] > 0 for k in ("over_full", "over_static"))
    require(m["criteria"]["useful"] is useful and m["criteria"]["adaptive"] is adaptive)


def render(r):
    verify(r)
    m = r["metrics"]
    decisions = {True: "passed", False: "did not pass"}
    lines = [
        "# Can distant sparse matches improve an unchanged F2 prediction?", "",
        "[Protocol](DESIGN.md) · [Reproduction](README.md) · "
        "[Original neural comparison](../remote_endpoint/TABLES.md)", "",
        f"The 262K base **{decisions[m['criteria']['useful']]}** the distant-history test. "
        f"It **{decisions[m['criteria']['adaptive']]}** the additional adaptation test.", "",
        "The first five rows of each panel give reference NLL minus the dynamic predictor’s NLL. "
        "The last two compare the full index against other histories without length adaptation. "
        "Positive differences favor the subtracted predictor. Units are nats per target.", "",
        "The buffer retains the final 266,240 positions. The full index can also match the first "
        "258,048 positions. An exchange replaces only those earliest positions. "
        "First and later refer to slots within each 32-token block.", "",
    ]
    for key, name in WIDTHS.items():
        v = m["scores"][key]
        lines += [f"## {name} neural base", "",
                  "| Reference or contrast | Mean [95% interval] | English | Chinese | First | Later |",
                  "|---|---:|---:|---:|---:|---:|"]
        for effect, label in LABELS.items():
            z = v["all"][effect]
            lo, hi = z["ci95"]
            lines.append(f"| {label} | {z['mean']:+.6f} [{lo:+.6f}, {hi:+.6f}] | "
                         f"{z['by_domain']['en']:+.6f} | {z['by_domain']['zh']:+.6f} | "
                         f"{v['first'][effect]['mean']:+.6f} | {v['later'][effect]['mean']:+.6f} |")
        lines += ["", "### Increased mean loss relative to the buffer on the full 256-token suffix", "",
                  "| Index | Histories worse / 40 | Mean positive increase over 40 | Maximum increase |",
                  "|---|---:|---:|---:|"]
        for label, metric in (("Full", "full_recipient_risk"), ("Dynamic", "recipient_risk")):
            a = m[metric][key]["all"]
            lines.append(f"| {label} | {a['regressions']} | {a['mean_positive_increase']:.7f} | "
                         f"{a['max_increase']:.7f} |")
        lines.append("")
    lines += ["## Match counts", "",
              "| Slots | Targets | Active | Remote | Remote correct | Exchanged remote | "
              "Exchanged remote correct | Changed from buffer | Changed on exchange |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for scope in SCOPES:
        a = r["observations"][scope]
        lines.append(f"| {scope.title()} | {a['targets']:,} | {a['active']:,} | {a['active_remote']} | "
                     f"{a['correct_remote']} | {a['exchanged_active_remote']} | "
                     f"{a['exchanged_correct_remote']} | {a['changed_from_buffer']} | "
                     f"{a['changed_by_exchange']} |")
    lines += ["", "A remote posting has a successor in the opening. Different match lengths can "
              "produce the same distribution. These are nested counts on the same suffixes.", "",
              "The dynamic prior starts balanced at the beginning of each scored suffix. Its excess loss "
              "over either child on the complete suffix is bounded by log(2)/256, or 0.0027077 nats "
              "rounded upward. That guarantee does not extend to a subset of slots or to the neural base.", "",
              "Intervals use 10,000 paired resamples at seed 42 with ten reciprocal pairs per language. "
              "Only the 262K base over all slots decides the two criteria. Development backgrounds are "
              "packed. The index is external to the neural model. This cannot establish generalization "
              "to natural long documents, speed or a benefit of an extra neural update."]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sha256", required=True)
    print(render(read(HERE / "trained-11778.json", parser.parse_args().sha256)))
