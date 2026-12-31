"""Verify the three public aggregates. Keep intervals attached to the reported estimands."""

from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PINS = {
    "donor_65/evidence/f2-8954.json":
        "f4bd025d5ae253bae7865ed415253c062ec1fbdc2a85d9a9c22b16be4605e826",
    "cued_65/evidence/f2-8954.json":
        "5fd2ac822fadb0fb3b91441a2c76f33f0248b174c218e589b1e271522a0207c2",
    "donor_65/coverage.json":
        "54704a1a5316e1926acee2998e79fa137b757efe151f732b710dde34f99a27db",
}
SLOTS = {"all": 10240, "first": 320, "later": 9920}
LANGUAGES = ("english", "chinese")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(raw, digest):
    check(sha256(raw).hexdigest() == digest, "Source digest mismatch")
    return json.loads(raw)


def inputs():
    return tuple(pinned((ROOT / p).read_bytes(), h) for p, h in PINS.items())


def fields(obj, **expected):
    for k, v in expected.items():
        check(type(obj.get(k)) is type(v) and obj[k] == v, f"Unexpected {k}")


def close(a, b):
    check(isclose(a, b, rel_tol=0, abs_tol=1e-12), "Mismatch in paired arithmetic")


def bindings(donor, cued, coverage):
    b = donor["binding"]
    fields(b, model="F2", step=8954, seed=42, split="development",
           precision="cpu-bf16", version="prefix-identity-65k-v1")
    fields(cued, protocol="frozen-cue-transfer-65-v1", arm=b["model"], step=b["step"],
           seed=b["seed"], split=b["split"], checkpoint=b["checkpoint"],
           parent=PINS["donor_65/evidence/f2-8954.json"])
    fields(coverage, release=b["release"], panel="constructed", split=b["split"], suffix=256)
    d, c = donor["results"], cued["results"]
    for result in (d, c):
        fields(result, rows=40, blocks=320, targets=10240, bootstrap=10000, seed=42)
    fields(d, clusters=20, eligible_interpretation=True)
    fields(c, pairs=d["clusters"], positive_pairs=17, negative_pairs=3, ties=0)
    domains = coverage["domains"]
    check(domains.keys() == set(LANGUAGES), "Unexpected coverage")
    for group in domains.values():
        fields(group, rows=20)
    for key, size in (("local", 37), ("extends", 2), ("crossing", 1)):
        fields(d["membership"][key], n=size)
        check(sum(v[key] for v in domains.values()) == size, "Ending member coverage")
    return d["effects"], c["contrasts"]["live"]


def values(entry):
    domains = entry["by_domain"]
    check(domains.keys() == set(LANGUAGES), "Unexpected domains")
    mu = entry["mean"]
    low, high = entry["ci95"]
    check(isfinite(low) and low <= mu <= high and isfinite(high), "Invalid interval")
    close(mu, sum(domains.values()) / 2)
    return mu, domains["english"], domains["chinese"]


def reconcile(d, c):
    """Recheck means on each language and the equal-weight average. Never difference CIs."""
    for group in (d, c):
        check(group.keys() == SLOTS.keys(), "Unexpected slot groups")
        for name, entry in group["all"].items():
            full, first, later = (values(group[k][name]) for k in SLOTS)
            for a, f, l in zip(full, first, later, strict=True):
                close(a, (f + 31*l) / 32)
    for slot in SLOTS:
        native, live = d[slot], c[slot]
        for k, v in (("short", "short_nll"), ("original_long", "native_nll"),
                     ("identity_gain", "native_identity")):
            for x, y in zip(native[k]["ci95"], live[v]["ci95"], strict=True):
                close(x, y)
        for i in range(3):
            ref = {k: values(v)[i] for k, v in native.items()}
            obs = {k: values(v)[i] for k, v in live.items()}
            close(ref["short"], obs["short_nll"])
            close(ref["original_long"], obs["native_nll"])
            close(ref["original_gain"], ref["short"] - ref["original_long"])
            close(ref["original_fixed_pair"], ref["short"] - ref["original_counter"])
            close(obs["short_minus_cued"], ref["short"] - obs["cued_nll"])
            close(obs["local_minus_cued"], ref["original_counter"] - obs["cued_nll"])
            close(obs["repair"], ref["original_long"] - obs["cued_nll"])
            close(obs["native_identity"], ref["identity_gain"])
            close(obs["native_identity"], ref["donated_long"] - ref["original_long"])
            close(obs["cued_identity"], ref["donated_long"] - obs["donated_repair"] - obs["cued_nll"])
            close(obs["identity_change"], obs["cued_identity"] - obs["native_identity"])
            close(obs["identity_change"], obs["repair"] - obs["donated_repair"])


def records(donor, cued, coverage):
    d, c = bindings(donor, cued, coverage)
    reconcile(d, c)
    rows = []

    def add(panel, slot, label, group, key, nll=None):
        m = group[slot][key] if key else None
        source = "effects" if group is d else "contrasts.live"
        rows.append(dict(
            panel=panel, slot=slot, condition=label,
            mean_nll=group[slot][nll]["mean"] if nll else None,
            paired_difference=m["mean"] if m else None,
            ci95_low=m["ci95"][0] if m else None, ci95_high=m["ci95"][1] if m else None,
            source=source, nll_key=nll, contrast_key=key, targets=SLOTS[slot],
            packed_rows=40, reciprocal_pairs=20, draws=10000, seed=42, step=8954,
            checkpoint_sha256=cued["checkpoint"],
        ))

    add("A", "all", "4K reference", d, None, "short")
    add("A", "all", "65K native", d, "original_gain", "original_long")
    add("A", "all", "65K cued", c, "short_minus_cued", "cued_nll")
    add("A", "all", "65K full state, local addresses", d, "original_fixed_pair", "original_counter")
    for slot in SLOTS:
        add("B", slot, "Original", c, "repair")
        add("B", slot, "Swapped", c, "donated_repair")
    for slot in SLOTS:
        add("C", slot, "Native", c, "native_identity")
        add("C", slot, "Cued", c, "cued_identity")
    for slot in SLOTS:
        add("supplement", slot, "Change in prefix sensitivity", c, "identity_change")
    add("supplement", "all", "Local minus cued", c, "local_minus_cued")
    return rows
