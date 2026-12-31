"""Independent document reduction, resampling and decision checks."""

from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .causal import continuations, marginal, require

PIN = "9b4f8c8b530a7cfef2fa0519fd7244d8b7410209cb87566df7e9e87b068bc4a8"
DOMAINS = ("english", "chinese", "math", "qa")
ARMS = ("F1", "F2")
ROOT = Path(__file__).resolve().parent.parent


def header(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "unrecognized aggregate")
    r = json.loads(raw)

    def checksum(relative):
        return sha256((ROOT / relative).read_bytes()).hexdigest()

    require(
        r["step"] == 8834 and r["seed"] == 42 and r["draws"] == 10000
        and r["split"] == "development" and r["domains"] == list(DOMAINS)
        and r["documents"] == 236 and r["targets"] == 236 * 256
        and r["protocol"] == checksum("suffix_transfer/DESIGN.md")
        and r["analysis"] == checksum("suffix_transfer/run.py")
        and r["source"] == {name: checksum("suffix_cache/" + name)
                            for name in ("index.py", "engine.py", "oracle.py")}
        and r["priors"] == {arm: checksum(f"pointer_posterior/evidence/{arm.lower()}-8834.json")
                            for arm in ARMS},
        "changed protocol, score panel or code",
    )
    audit = r["audit"]
    require(
        audit["indexed_suffixes"] == 472 and audit["independent_scans"] == 944
        and 0 <= audit["absolute_loss_error"] < 1e-10
        and 0 <= audit["max_abs_log_product_residual"] < 1e-9,
        "invalid original diagnostics",
    )
    return r


def coverage(active, correct):
    out = {}
    for i, name in enumerate((*DOMAINS, "all")):
        rows = slice(59*i, 59*(i+1)) if i < 4 else slice(None)
        n = active[rows].size
        a, c = int(active[rows].sum()), int(correct[rows].sum())
        out[name] = dict(targets=n, active=a, correct=c, hit_fraction=c/n, abstain_fraction=(n-a)/n)
    return out


def estimates(inputs, caches):
    _, cue, equal, old = inputs
    require(
        set(old) == {"native", "short"} and cue.shape == equal.shape == (236, 256)
        and all(v.shape == (236,) for v in old.values())
        and all(np.isfinite(v).all() and v.min() >= 0 for v in (cue, equal, *old.values())),
        "incomplete neural controls",
    )
    result = dict(cue=cue.mean(-1), equal=equal.mean(-1), **old)
    for width in (4, 16):
        active, sparse = caches[width]
        fixed, static, posterior = marginal(cue, active, sparse)
        for name, values in zip(("fixed", "static", "posterior"), (fixed, static, posterior)):
            result[f"{name}_{width}"] = values.mean(-1)
    for name, control in (("gain", "cue"), ("gain_equal", "equal"), ("gain_short", "short"),
                          ("gain_native", "native"), ("iteration", "static_16"),
                          ("last_vs_fixed", "fixed_16"), ("extra", "posterior_4")):
        result[name] = result[control] - result["posterior_16"]
    result["short_vs_fixed"] = result["fixed_4"] - result["posterior_4"]
    change = cue - posterior
    right = sparse > 0
    first = np.arange(256) % 32 == 0
    result.update(
        first=change[:, first].mean(1), later=change[:, ~first].mean(1),
        gain_correct=(change * right).mean(1), gain_elsewhere=(change * ~right).mean(1),
    )
    require(
        np.allclose(result["gain_correct"] + result["gain_elsewhere"], result["gain"], rtol=0, atol=1e-12)
        and np.allclose((result["first"] + result["later"]*31)/32, result["gain"], rtol=0, atol=1e-12),
        "target decomposition mismatch",
    )
    return result


def resample(x, draws):
    """Sample documents directly, retaining paired conditions and domain balance."""
    require(x.shape == (236,) and np.isfinite(x).all(), "wrong sampling units")
    groups = x.reshape(4, 59)
    boot = np.zeros(10000)
    means, omit_group, omit_document = {}, {}, []
    for i, name in enumerate(DOMAINS):
        row = groups[i]
        boot += row[draws[i]].mean(1) / 4
        means[name] = float(row.mean())
        others = float(np.delete(groups, i, axis=0).mean())
        omit_group[name] = others
        for j in range(59):
            omit_document.append(float((3 * others + np.delete(row, j).mean()) / 4))
    return dict(
        by_domain=means, mean=float(x.mean()), median=float(np.median(x)),
        ci95=np.percentile(boot, (2.5, 97.5)).tolist(),
        positive=int((x > 1e-12).sum()), negative=int((x < -1e-12).sum()),
        ties=int((abs(x) <= 1e-12).sum()),
        omit_one_domain=omit_group, omit_one_document=[min(omit_document), max(omit_document)],
    )


def decisions(rows, gaps):
    def positive(key):
        return {a: rows[a][key]["ci95"][0] > 0 for a in ARMS}

    primary, secondary = positive("gain"), positive("gain_equal")
    transfer = {a: primary[a] and secondary[a] for a in ARMS}
    return dict(
        transfer=transfer, common=all(transfer.values()),
        reader_gap=gaps["posterior_16"]["ci95"][0] > 0,
        iteration=positive("iteration"), longer=positive("extra"),
    )


def compare(expected, actual, key="aggregate"):
    require(type(expected) is type(actual), "wrong field type at " + key)
    if type(expected) is dict:
        require(expected.keys() == actual.keys(), "wrong field list at " + key)
        for k in expected:
            compare(expected[k], actual[k], key + "." + k)
    elif type(expected) is list:
        require(len(expected) == len(actual), "wrong vector length at " + key)
        for v, w in zip(expected, actual, strict=True):
            compare(v, w, key)
    elif type(expected) is float:
        require(math.isclose(expected, actual, rel_tol=0, abs_tol=1e-11), "estimate mismatch at " + key)
    else:
        require(expected == actual, "count or decision mismatch at " + key)


def verify(report, inputs):
    ids = inputs["F1"][0]
    require(
        ids.shape == (236, 16384) and ids.dtype.kind in "iu"
        and ids.min() >= 0 and ids.max() < 248070
        and np.array_equal(ids, inputs["F2"][0])
        and len({row[-256:].tobytes() for row in ids}) == 236,
        "unmatched histories, invalid IDs or repeated targets",
    )
    caches = {size: continuations(ids[:, -(size * 1024):]) for size in (4, 16)}
    for k, (active, sparse) in caches.items():
        compare(coverage(active, sparse > 0), report["coverage"][str(k * 1024)])
    f1, f2 = per_reader = [estimates(inputs[a], caches) for a in ARMS]
    contrasts = {k: f1[k] - f2[k] for k in ("cue", "equal", "posterior_4", "posterior_16")}
    contrasts["gain_F2_minus_F1"] = contrasts["posterior_16"] - contrasts["cue"]
    draws = np.random.Generator(np.random.PCG64(42)).integers(59, size=(4, 10000, 59))

    def table(values):
        return {key: resample(x, draws) for key, x in values.items()}

    rows = {a: table(v) for a, v in zip(ARMS, per_reader, strict=True)}
    paired = table(contrasts)
    compare(rows, report["readers"])
    compare(paired, report["contrasts"])
    compare(decisions(rows, paired), report["decision"])
