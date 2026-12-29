"""Development-only paired measurements. Importing the module loads no cases."""

import numpy as np
import torch
from torch.nn import functional as F

from data import check
from evaluation import development as dev, lexical as audit, linked, route_position as layout
from .intervention import score_slots

MODES = ("learned", "frozen", "learned_head_off")
CONDITIONS = ("original", "removed", "latest", "unrelated", "source_shift", "query_earlier")
SCOPES = ("all", "trained", "untrained")


class BoundScores:
    """Read the same bank for every token and every reveal, without another route."""

    def __init__(self, model, bank, address):
        self.model = model
        self.bank = bank
        self.address = address
        self.gate = None

    def __getattr__(self, name):
        return getattr(self.model, name)

    def score_slots(self, h, bank, selection, *, copy=True):
        check(bank is self.bank and copy, "inconsistent paired bank")
        if self.gate is None:
            self.gate = self.model.copy_head.terms(h, bank[5]).log_copy.exp()
        return score_slots(self.model, h, bank, selection, self.address)


def _address(reader, visible, bank):
    check(len(bank) == 6, "missing deployed copy read")
    read = bank[5]
    check(read.ids.size(-1) == 32 and bool(read.valid.all()), "require two complete selected pages")
    return reader(visible, read.ids.unflatten(-1, (2, 16)), read.valid.unflatten(-1, (2, 16)))


def prepare(m, reader, state, seed):
    """The single live route. There is deliberately no label or oracle argument."""
    view = audit._Observer(m)
    prepared, meta = linked._read(view, state, seed, "learned")
    check(len(view.reads) == 1, "multiple routes")
    route = view.reads[0]
    route["regions"] = meta["regions"]
    check(len(route["selected"]) == 2 and meta["pages"] == route["selected"], "selected pair")
    visible = state.copy_ids.chunks[-1][:, -1:]
    address = _address(reader, visible, prepared[2])
    return prepared, route, address


def measure(m, trial, seed, target, stale=None):
    """The original evaluator completes generation before exposing true tokens."""
    prepared, route, address = trial
    bound = BoundScores(m, prepared[2], address)
    top, _ = address.top()
    n = len(target)
    complete = (address.ids[0, 0, :, None] == target[None]).any(0).all()
    result = dict(
        learned=linked._score(m, prepared, seed, target, stale),
        frozen=linked._score(bound, prepared, seed, target, stale),
        learned_head_off=linked._score(m, prepared, seed, target, stale, copy=False),
        standalone_exact=int((top[0, 0, :n] == target).all()),
        standalone_active=int(address.informative[0, 0, :n].sum()),
        target_supported=int(complete),
        tokens=n,
        valid_candidates=len(route["candidates"]),
    )
    check(bound.gate is not None, "unobserved copy gate")
    result["mean_gate"] = float(bound.gate[0, 0, :n].mean())
    return result


@torch.inference_mode()
def score_document(m, reader, tokens, annotations, task, seed):
    rows = []
    state = None
    cursor = 0
    for j, ann in enumerate(annotations):
        a, b = ann["answer"]
        check(
            cursor < a and a % 32 == 0 and 3 <= b - a <= 4 and b <= len(tokens),
            "unaligned linked answer",
        )
        state = m.commit(dev._tensor(m, tokens[None, cursor:a]), state)
        cursor = a
        trial = prepare(m, reader, state, seed + j)
        # Labels and task-specific checks are confined to scoring after the read.
        route = trial[1]
        evidence = ann["evidence"]
        pages = linked.required_pages(task, evidence)
        stale = (
            dev._tensor(m, tokens[evidence[0] + 8 : evidence[0] + 12]) if task == "update" else None
        )
        result = measure(m, trial, seed + j, dev._tensor(m, tokens[a:b]), stale)
        first = route["selected"][0]
        for name in ("candidates", "shortlist", "selected"):
            result["candidate" if name == "candidates" else name] = sum(
                p in route[name] for p in pages
            )
        # The original region IDs are available in the live observer's diagnostics.
        result.update(
            query=j,
            pages=len(pages),
            region=sum(p // 8 in route["regions"] for p in pages),
            stale_page=int(task == "update" and evidence[0] // 16 in route["selected"]),
            first_required=int(first in pages),
            first_evidence=int(first == pages[0]),
            reply_first=None if task == "math" else int(first == pages[-1]),
            stale_first=int(first == evidence[0] // 16) if task == "update" else None,
        )
        rows.append(result)
    return rows


def inputs(doc, d, j, n=16384):
    """Construct the existing layouts and move the complete visible page by one token."""
    original, labels, pos = dev.probe(doc, n, j, 4200 + d * 100 + j)
    ident, (base, shifted), answer = layout.layouts(doc, d, j, n=n)
    check(
        np.array_equal(base, original[0]) and np.array_equal(answer, labels[0]), "primary mismatch"
    )
    earlier = base.copy()
    earlier[-16:] = np.roll(base[-16:], -1)
    ident.pop("companion")
    ident["earlier"] = dev._digest(earlier)
    return ident, (*original, shifted, earlier), (*labels, answer, answer)


@torch.inference_mode()
def binding(m, reader, doc, d, j, n=16384):
    identity, prefixes, labels = inputs(doc, d, j, n)
    seed = 9000 + d * 20 + j
    scores = {}
    original = None
    for name, prefix, label in zip(CONDITIONS, prefixes, labels, strict=True):
        state = m.commit(dev._tensor(m, prefix[None]))
        trial = prepare(m, reader, state, seed)
        _, route, address = trial
        target = dev._tensor(m, label)
        stale = dev._tensor(m, labels[0]) if name == "latest" else None
        row = measure(m, trial, seed, target, stale)
        if name in ("original", "source_shift", "query_earlier"):
            page = identity["page"]
            row.update(
                hit=int(page in route["selected"]), reply_first=int(page == route["selected"][0])
            )
        if name == "original":
            original = route["selected"]
            # Reader-only sensitivity holds this identical live pair fixed.
            visible = state.copy_ids.chunks[-1][:, -1:].roll(-1, -1)
            shifted = _address(reader, visible, trial[0][2])
            row["same_pair_shift_exact"] = int(
                (shifted.top()[0][0, 0, : len(target)] == target).all()
            )
        if name == "query_earlier":
            row["same_pair"] = int(route["selected"] == original)
        scores[name] = row
    return dict(identity=identity, scores=scores)


@torch.inference_mode()
def suffix(m, reader, seq):
    """Score every suffix token, retaining all untrained output positions as controls."""
    b, n = seq.shape
    s = dev.SUFFIX // 32
    check(
        not m.training and m.cfg.decoder == "diffusion" and n > dev.SUFFIX and n % 32 == 0,
        "invalid suffix scoring model or input",
    )
    past = m.commit(seq[:, : -dev.SUFFIX])
    x = seq[:, -dev.SUFFIX :].reshape(b, s, 32)
    rot = m.rotation(x, n - dev.SUFFIX)
    plan, bank, selected, _, _ = m.prepare(x, rot, False, False, past)
    boundaries = torch.arange(s, device=x.device) * 2 + (n - dev.SUFFIX) // 16
    check(
        bool(((selected >= 0) & (selected < boundaries[None, :, None] - 1)).all())
        and bool((selected[..., 0] != selected[..., 1]).all()),
        "invalid historical pair",
    )
    visible = torch.cat((past.copy_ids.chunks[-1][:, -1:].long(), x[:, :-1, 16:]), 1)
    address = _address(reader, visible, bank)
    bound = BoundScores(m, bank, address)
    supported = reader.kernel.flatten(1).ne(0).any(1)
    check(
        int(supported.sum()) == 4 and not address.informative[..., ~supported].any(),
        "unexpected trained destination inventory",
    )
    t = x.new_full((b, s), 4)
    scores = {name: [] for name in MODES}
    full = {}
    drift = []
    for k in range(32):
        observed = x.clone()
        observed[:, :, k:] = m.cfg.mask_id
        h, _, mass = m.denoise(observed, t.fill_(4 - k // 8), rot, plan, bank)
        if k == 0:
            check(bool(torch.isfinite(mass).all()), "nonfinite background")
        original = None
        for name, net, enabled in zip(MODES, (m, bound, m), (True, True, False), strict=True):
            if k == 0:
                full[name] = dev._block_scores(net, h, x, bank, copy=enabled)[0]
            logits = dev.slot_logits(net, h, bank, k, copy=enabled)
            if name == "learned":
                original = logits
            elif name == "frozen":
                drift.append((logits - original).abs().amax(-1))
            y = x[:, :, k]
            ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
            scores[name].append(torch.stack((ce, (logits.argmax(-1) == y).float()), -1))
        del logits, original
    drift = torch.stack(drift, -1)
    check(
        bool(torch.isfinite(drift).all()) and not drift[~address.informative].any(),
        "frozen intervention changed an inactive causal output",
    )
    check(
        torch.equal(full["learned"][~address.informative], full["frozen"][~address.informative]),
        "frozen intervention changed an inactive masked output",
    )
    groups = {"all": torch.ones_like(supported), "trained": supported, "untrained": ~supported}
    result = [{} for _ in range(b)]
    values = {name: torch.stack(v, 2) for name, v in scores.items()}
    for scope, mask in groups.items():
        counts = address.informative[:, :, mask].sum((1, 2)).tolist()
        for i, row in enumerate(result):
            row[scope] = dict(tokens=s * int(mask.sum()), active=counts[i])
        for name in MODES:
            ce, ok = values[name][:, :, mask].unbind(-1)
            ms = full[name][:, :, mask]
            v = torch.stack([ce.mean((1, 2)), ok.mean((1, 2)), ms.mean((1, 2))], 1)
            check(bool(torch.isfinite(v).all()), "nonfinite suffix metrics")
            for row, metrics in zip(result, v.tolist(), strict=True):
                row[scope][name] = dict(zip(("nll", "accuracy", "masked"), metrics, strict=True))
    return result


def shard(m, reader, root, rank, world):
    check(0 <= rank < world, "invalid development shard")
    docs = []
    for identity, tokens, annotations in linked.documents(root, rank, world):
        seed = 210000 + linked.LANGUAGES.index(identity["domain"]) * 10000 + identity["id"] * 100
        rows = score_document(m, reader, tokens, annotations, identity["task"], seed)
        docs.append(dict(identity, answers=rows))
    panel = dev.panel(root)
    probes = [
        binding(m, reader, panel[d, j], d, j) for d in range(2) for j in range(rank, 20, world)
    ]
    language = []
    for d, domain in enumerate(dev.DOMAINS):
        for start in range(rank * 2, 64, world * 2):
            batch = panel[d, start : start + 2, :16384]
            ids = dev._tensor(m, batch)
            short = suffix(m, reader, ids[:, -4096:])
            long = suffix(m, reader, ids)
            for i, doc in enumerate(batch):
                language.append(
                    dict(
                        domain=domain,
                        id=start + i,
                        source=dev._digest(doc),
                        suffix=dev._digest(doc[-dev.SUFFIX :]),
                        short=short[i],
                        long=long[i],
                    )
                )
    return dict(rank=rank, world=world, linked=docs, bindings=probes, language=language)
