"""A complete sequence of causal decisions with independent read and loss checks."""

from collections import Counter
from math import fsum

import numpy as np

from passage_read.observe import Reader, Prior, _base, _query_inputs
from passage_read.reference import Reference
from short_report_262 import require

from .evidence import verify
from .index import Index
from .mix import State


ARMS = ("guard", "rotate", "donor", "exchange", "plain", "all", "prefix", "prior")


def policy(name):
    require(name in ARMS, "unknown arm")
    return "guard" if name in ("rotate", "donor", "exchange") else name


def _checked(index, reference, opening, query, *, rotated=False):
    """Run an actual lookup and reconstruct uniform values from the original opening."""
    item = index.read(query, rotated=rotated)
    blocks, scores, _ = reference.read(query, rotated=rotated)
    require((item.blocks, item.scores) == (blocks, scores), "different address")
    shift = len(opening) // 512 if rotated else 0
    src = opening.reshape(-1, 256)
    rows = [(k + shift) % len(src) for k in blocks]
    ids = src[rows, 128:].ravel()
    words, counts = np.unique(ids, return_counts=True)
    atoms = tuple((int(k), int(n) / len(ids)) for k, n in zip(words, counts, strict=True))
    require(item.atoms == atoms, "wrong values")
    require(len(item.blocks) <= item.votes <= 512 and len(ids) <= 512, "lookup bound")
    return item


def replay(tail, start, words, native, full, swap):
    """Only the passed causal suffix and the two original, authenticated openings enter."""
    tail, intact, partner = _query_inputs(tail, full[0], swap[0])
    require((start, len(intact)) in ((16128, 12288), (524032, 258048)), "wrong history")
    require(len(words) == len(native) == 256
            and all(len(v[1]) == len(v[2]) == len(v[3]["safe"]) == 256 for v in (full, swap)),
            "incorrect score count")
    sources = (intact, partner)
    tables = [(Index(x), Reference(x), x) for x in sources]
    parents = [(Reader(), Prior()) for _ in sources]
    accepted = np.empty(400, dtype=np.uint32)
    accepted[:144] = tail
    post = {k: State(policy(k)) for k in ARMS}
    stopped = set()
    records = {k: [] for k in ARMS}
    work = {k: Counter() for k in ARMS}
    groups = {"present": [], "absent": []}
    mass = []
    for i in range(256):
        # Pin all allowances before any lookup or reading the current target.
        decisions = {k: state.allow for k, state in post.items()}
        require(all(state.step == i for state in post.values())
                and all(not decisions[k] for k in stopped), "wrong lifecycle")
        stopped.update(k for k, read in decisions.items() if not read)
        query = accepted[i:i+128].copy()
        query.setflags(write=False)
        require(np.array_equal(query, np.concatenate((tail, words[:i]))[-144:-16]),
                "query crossed the causal cut")
        priors = [_base(*states, x, (v[1][i], v[2][i]), start + i)
                  for states, x, v in zip(parents, sources, (full, swap), strict=True)]
        base = [u[1].laws["safe"] for u in priors]
        forecasts = {}
        # The primary read executes separately. Control paths at the same
        # position may reuse a control-only lookup. Charge each in full.
        shared = {}
        for k, state in post.items():
            parent = base[int(k == "exchange")]
            atoms = ()
            if decisions[k]:
                partner_read = int(k in ("donor", "exchange"))
                key = (partner_read, k == "rotate", k == "guard")
                if key not in shared:
                    shared[key] = _checked(*tables[partner_read], query, rotated=k == "rotate")
                item = shared[key]
                atoms = item.atoms
                work[k].update(reads=1, hits=int(bool(atoms)), votes=item.votes,
                               blocks=len(item.blocks), atoms=len(atoms))
            forecasts[k] = state.predict(parent, atoms)
        mass.append(base[0].base * forecasts["guard"].rate)

        y, nll = int(words[i]), float(native[i])
        for j, ((old, forecast), view) in enumerate(zip(priors, (full, swap), strict=True)):
            loss, state = forecast.observe(y, nll)
            earlier, reader = old.observe(y, nll)
            require(earlier == loss["keep"] == view[3]["keep"][i]
                    and loss["safe"] == view[3]["safe"][i], "changed parent")
            parents[j] = reader, state
        for k, f in forecasts.items():
            value, post[k] = f.observe(y, nll)
            s = float(dict(f.base.atoms).get(y, 0.))
            h = float(dict(f.atoms).get(y, 0.))
            safe = float((swap if k == "exchange" else full)[3]["safe"][i])
            records[k].append((decisions[k], bool(f.atoms), float(f.base.base), s, h,
                               nll, safe, f.rate, value))
            if k == "guard":
                groups["present" if s > 0 else "absent"].append((safe - value, decisions[k]))
        accepted[i+144] = y

    checks = {k: verify(policy(k), rows) for k, rows in records.items()}
    require(all(v.step == 256 and not v.allow for v in post.values()), "suffix incomplete")
    for k in ARMS:
        require(checks[k]["reads"] == work[k]["reads"], "inconsistent retrieval count")
    pieces = {k: dict(count=len(z), reads=sum(int(r) for _, r in z),
                      gain=fsum(d for d, _ in z)) for k, z in groups.items()}
    return dict(losses={k: fsum(r[-1] for r in rows) / 256 for k, rows in records.items()},
                checks=checks, work=work, parts=pieces, index_bytes=tables[0][0].nbytes,
                mass=fsum(mass), peak_mass=max(mass))
