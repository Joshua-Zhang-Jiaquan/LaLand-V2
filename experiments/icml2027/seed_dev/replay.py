"""Paired prefix commitment without changes to reads, reveal RNG or scoring."""

import torch

from data import check
from evaluation import development as dev, lexical, linked
from evaluation.long_context import digest
from .protocol import SPAN, WORLD


def _compatible(model):
    cfg = model.cfg
    check(
        not model.training
        and cfg.location == "persistent"
        and cfg.refinement == "diffusion"
        and cfg.decoder == "diffusion"
        and cfg.rounds == 2
        and cfg.copy_dim == 64
        and lexical._method(model) == "lexical",
        "expected the persistent latent lexical model",
    )


def _rebuild(model, pieces, seed):
    state = None
    for piece in pieces:
        state = model.commit(piece, state, seeds=seed)
    return state


@torch.inference_mode()
def document(model, tokens, annotations, task, seed):
    """Increment historical carry once, rebuild aligned carry per query with original cuts."""
    _compatible(model)
    check(len(tokens) <= SPAN and 0 < len(annotations) <= 16, "development bounds")
    cursor = 0
    pieces, prior, legacy, aligned, changes = [], None, [], [], []
    recomputed = 0
    for q, ann in enumerate(annotations):
        a, b = ann["answer"]
        check(
            cursor < a and a % 32 == 0 and 3 <= b - a <= 4 and b <= len(tokens),
            "unaligned or out-of-range answer",
        )
        r = seed + q
        piece = dev._tensor(model, tokens[None, cursor:a])
        pieces.append(piece)
        prior = model.commit(piece, prior)
        cursor = a
        fresh = _rebuild(model, pieces, r)
        recomputed += a
        check(
            prior.latent is not None
            and fresh.latent is not None
            and prior.latent.shape == fresh.latent.shape,
            "missing persistent state",
        )
        changes.append((prior.latent.float() - fresh.latent.float()).abs().amax())
        observer = lexical._Observer(model)
        old, route = linked._read(observer, prior, r, "learned")
        new, other = linked._read(observer, fresh, r, "learned")
        # Compare all candidate, shortlist, region and ordered page IDs before
        # extracting any label or passing it to the existing deployed scorer.
        check(
            len(observer.reads) == 2 and route == other and observer.reads[0] == observer.reads[1],
            "seed changed lexical routing",
        )
        del fresh
        target = dev._tensor(model, tokens[a:b])
        evidence = ann["evidence"]
        stale = (
            dev._tensor(model, tokens[evidence[0] + 8 : evidence[0] + 12])
            if task == "update"
            else None
        )
        required = linked.required_pages(task, evidence)
        shared = dict(
            query=q,
            tokens=b - a,
            pages=len(required),
            selected=sum(i in route["pages"] for i in required),
            shortlist=sum(i in route["shortlist"] for i in required),
            region=sum(i // 8 in route["regions"] for i in required),
            stale_page=int(task == "update" and evidence[0] // 16 in route["pages"]),
        )
        for rows, prepared in ((legacy, old), (aligned, new)):
            rows.append(dict(**shared, learned=linked._score(model, prepared, r, target, stale)))
        del old, new, prepared
    drift = torch.stack(changes)
    check(bool(torch.isfinite(drift).all()), "nonfinite persistent state")
    return (
        legacy,
        aligned,
        dict(
            legacy_positions=cursor,
            aligned_positions=recomputed,
            queries=len(annotations),
            latent_changed=int((drift > 0).sum()),
            latent_max_abs=float(drift.max()),
        ),
    )


class _Probe(lexical._Observer):
    def __init__(self, model, r, aligned):
        super().__init__(model)
        self.r = r
        self.aligned = aligned
        self.calls = 0

    def commit(self, ids):
        self.calls += 1
        return self.model.commit(ids, seeds=self.r) if self.aligned else self.model.commit(ids)

    def predict(self, state, *, seed, diagnostics):
        check(seed == self.r, "changed reveal seed")
        return super().predict(state, seed=seed, diagnostics=diagnostics)


@torch.inference_mode()
def single_key(model, doc, d, j, *, n=SPAN):
    _compatible(model)
    check(d in (0, 1) and 0 <= j < 20 and n <= SPAN and n <= len(doc), "probe bounds")
    r = 9000 + 20 * d + j
    a, b = _Probe(model, r, False), _Probe(model, r, True)
    old = dev.retrieval_row(a, doc, n, d, j)
    new = dev.retrieval_row(b, doc, n, d, j)
    check(
        a.calls == b.calls == len(a.reads) == 4 and a.reads == b.reads,
        "seed changed a single-key route",
    )
    return old, new


@torch.inference_mode()
def evaluate(model, root, rank, original):
    """A shard is used in memory only. Never write the paired documents to disk."""
    _compatible(model)
    check(0 <= rank < WORLD, "invalid rank")
    dev_panel = dev.panel(root)
    trials, historical, old_docs = [], [], []
    for d in range(2):
        for j in range(rank, 20, WORLD):
            old, new = single_key(model, dev_panel[d, j], d, j)
            check(old == original["trials"][20 * d + j], "legacy probe does not replay")
            trials.append(new)
            historical.append(old)
    records, work = [], []
    for item, (identity, tokens, annotations) in enumerate(linked.documents(root, rank, WORLD)):
        expected = original["linked"]["records"][rank + WORLD * item]
        check(
            all(identity[k] == expected[k] for k in identity)
            and len(annotations) == 16
            and len(tokens) == SPAN,
            "linked source mismatch",
        )
        seed = 210000 + linked.LANGUAGES.index(identity["domain"]) * 10000 + identity["id"] * 100
        old, new, account = document(model, tokens, annotations, identity["task"], seed)
        check(old == expected["answers"], "legacy linked answers do not replay")
        records.append(dict(identity, answers=new))
        old_docs.append(dict(identity, answers=old))
        work.append(account)
    check(len(records) == 4, "incomplete development shard")
    return dict(
        rank=rank, trials=trials, records=records, work=work, replay=digest([historical, old_docs])
    )
