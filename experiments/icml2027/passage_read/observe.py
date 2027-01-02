"""Read a pair of openings at an identical causal cut and check every prefix."""
from math import exp, fsum

import numpy as np

from calibrated_cache import State as Reader
from remote_abstain.shares import predict as allocate
from short_report_262 import require
from vote_state.filter import State as Prior

from .index import Index
from .mix import State
from .reference import Reference, verify

ARMS = ("read", "rotate", "donor", "exchange", "flat")


def _checked(index, oracle, query, *, rotated=False):
    p = index.read(query, rotated=rotated)
    require((p.blocks, p.scores, p.atoms) == oracle.read(query, rotated=rotated),
            "different addresses or histogram")
    return p


def _uniform(opening, blocks):
    if not blocks:
        return ()
    values = opening.reshape(-1, 256)[list(blocks), 128:]
    words, counts = np.unique(values, return_counts=True)
    return tuple((int(k), int(n) / values.size) for k, n in zip(words, counts, strict=True))


def _base(reader, prior, opening, event, position):
    row, group = event
    current = reader.predict(row, group, position)
    pair = allocate(current, opening, row, group, position)
    pred = prior.predict(pair.intact, pair.abstain, current.gate,
                         any(v.remote for v in pair.votes))
    return current, pred


def _query_inputs(tail, intact, partner):
    out = []
    for ids, valid in ((tail, (144,)), (intact, (12288, 258048)), (partner, (len(intact),))):
        ids = np.asarray(ids)
        require(ids.ndim == 1 and ids.size in valid and ids.dtype.kind in "iu"
                and ids.min() >= 0 and ids.max() < 248070, "invalid committed IDs")
        out.append(ids.astype(np.uint32, copy=True))
    return out


def replay(tail, start, words, native, full, swap):
    """Each view supplies its opening, posting lists, groups and previously checked losses."""
    tail, intact, partner = _query_inputs(tail, full[0], swap[0])
    require((start, len(intact)) in ((16128, 12288), (524032, 258048)), "wrong history")
    require(len(words) == len(native) == 256
            and all(len(view[1]) == len(view[2]) == len(view[3]["safe"]) == 256
                    for view in (full, swap)), "wrong number of forecasts")
    openings = (intact, partner)
    indexes = tuple(Index(x) for x in openings)
    oracles = tuple(Reference(x) for x in openings)
    parents = [(Reader(), Prior()) for _ in openings]
    committed = np.empty(144 + 256, dtype=np.uint32)
    committed[:144] = tail
    post = {k: State() for k in ARMS}
    losses = {k: [] for k in ARMS}
    assigned = {k: [] for k in ARMS}
    subsets = {"present": [], "absent": []}
    work = dict(index_bytes=indexes[0].nbytes, retrieved=0, blocks=0, atoms=0,
                max_atoms=0, peak_rate=0., rate_sum=0., changed=0, outside=0)
    for i in range(256):
        # The final 16 available IDs are deliberately excluded.
        query = committed[i:i + 128].copy()
        query.setflags(write=False)
        if i:
            require(np.array_equal(query, np.concatenate((tail, words[:i]))[-144:-16]),
                    "wrong age of query")
        main = _checked(indexes[0], oracles[0], query)
        rot = _checked(indexes[0], oracles[0], query, rotated=True)
        other = _checked(indexes[1], oracles[1], query)
        require((main.blocks, main.scores) == (rot.blocks, rot.scores), "changed rotation keys")
        atoms = dict(read=main.atoms, rotate=rot.atoms, donor=other.atoms,
                     exchange=other.atoms, flat=_uniform(intact, main.blocks))
        base = [_base(*prior, opening, (view[1][i], view[2][i]), start + i)
                for prior, opening, view in zip(parents, openings, (full, swap), strict=True)]
        safe, exchanged = (z[1].laws["safe"] for z in base)
        require(all(s.step == i for s in post.values()), "wrong suffix clock")
        pdf = {k: post[k].predict(exchanged if k == "exchange" else safe, atoms[k])
               for k in ARMS}
        work["retrieved"] += int(bool(main.atoms))
        work["blocks"] += len(main.blocks)
        work["atoms"] += len(main.atoms)
        work["max_atoms"] = max(work["max_atoms"], len(main.atoms))
        rate = exp(pdf["read"].log_value)
        work["rate_sum"] += rate
        work["peak_rate"] = max(work["peak_rate"], rate)
        work["changed"] += int(main.atoms != rot.atoms)
        support = {w for w, p in safe.atoms if p > 0.}
        work["outside"] += sum(w not in support for w, _ in main.atoms)

        # The token and its native loss enter only after all forecasts are complete.
        y, nll = int(words[i]), float(native[i])
        for k, f in pdf.items():
            value, h, post[k] = f.observe(y, nll)
            losses[k].append(value)
            assigned[k].append(h)
        for j, ((current, pred), view) in enumerate(zip(base, (full, swap), strict=True)):
            score, gate = pred.observe(y, nll)
            expected, reader = current.observe(y, nll)
            require(expected == score["keep"] == view[3]["keep"][i]
                    and score["safe"] == view[3]["safe"][i], "base changed")
            parents[j] = reader, gate
        part = "present" if y in support else "absent"
        subsets[part].append((full[3]["safe"][i] - losses["read"][-1],
                              bool(assigned["read"][-1])))
        committed[144 + i] = y
    require(all(s.step == 256 for s in post.values()), "incomplete suffix")
    error = {}
    for k in ARMS:
        prior = swap if k == "exchange" else full
        error[k] = verify(tuple(prior[3]["safe"]), tuple(assigned[k]), tuple(losses[k]))
    pieces = {k: dict(count=len(rows), supported=sum(int(t) for _, t in rows),
                      gain=fsum(a for a, _ in rows)) for k, rows in subsets.items()}
    return dict(losses={k: fsum(v) / 256 for k, v in losses.items()},
                checks=error, work=work, parts=pieces)
