"""Keep the native state, decoder and vocabulary. Only the second pointer sees a shorter index."""

import numpy as np
import torch

from confirmation_training.binding import bind
from copy_state.dense import addresses
from donor_65.members import require
from pointer_posterior import network as ptr, scoring
from scope_pages import from_diagnostics
from source_131 import LENGTH, SHORT, TARGETS
from source_131.observation import history
from window_gain import digest


def equal(a, b):
    """Use the same formula in the dense audit and on the scored trajectories."""
    return {
        "cued": a,
        "alternate": b,
        "posterior": np.log(2.0) - np.logaddexp(-a, -b),
    }, np.zeros_like(a)


def observe(net, view, prefix, tail):
    require(
        not net.training
        and not torch.is_grad_enabled()
        and net.cfg.decoder == "ar"
        and net.cfg.alignment
        and net.cfg.retrieval == "lexical"
        and net.cfg.correction == "surviving"
        and net.cfg.rounds == 2
        and not net.cfg.hierarchy
        and view.dtype == torch.long
        and view.device.type == "cpu"
        and view.ndim == 2
        and view.shape[0] == 1
        and (view.shape[1], tail) in ((LENGTH, SHORT), (12288, 4096)),
        "expected the F2 linear reader and aligned input",
    )
    labels = view[:, -TARGETS:].reshape(1, 8, 32)
    offset = view.shape[1] - TARGETS
    rot = net.rotation(labels, offset)
    diagnostics = {}
    with ptr.trace(net.refiner) as streams:
        plan, bank, pages, _, carry = net.prepare(
            labels, rot, False, False, prefix, diagnostics=diagnostics
        )
    global_ids, recent_ids = from_diagnostics(
        diagnostics, offset=offset // 16, start=(view.size(1) - tail) // 16
    )
    require(torch.equal(pages, global_ids), "primary page order changed")
    hidden, _, mass = net.denoise(
        labels, labels.new_ones(labels.shape[:2]), rot, plan, bank
    )
    require(
        torch.isfinite(mass).all() and torch.isfinite(hidden).all(), "nonfinite decoder"
    )
    primary = bank[5]
    addresses(view, global_ids, primary)
    # Independent control outside the algorithm's work count for page gathers.
    rebuilt = ptr.rebuild(net, carry, global_ids, primary.recent, streams)
    require(
        all(torch.equal(x, y) for x, y in zip(primary, rebuilt, strict=True)),
        "query reconstruction",
    )
    change = (global_ids != recent_ids).any(-1)
    alternate = hidden
    second = primary
    if change.any():
        second = ptr.rebuild(net, carry, recent_ids, primary.recent, streams)
        addresses(view, recent_ids, second)
        shared = hidden[..., : net.cfg.d_model]
        adjusted = net.copy_head.adjustment(shared, second.recent, labels, second)
        alternate = torch.cat([shared, adjusted], dim=-1)
        require(
            torch.equal(alternate[~change], hidden[~change])
            and all(
                torch.equal(x[~change], y[~change])
                for x, y in zip(primary, second, strict=True)
            ),
            "equal addresses changed copy input",
        )
    return ptr.Evidence(
        labels, hidden, alternate, primary, second, change, recent_ids, global_ids
    )


def score(net, view, prefix, tail, audit):
    with scoring.traffic(net) as work:
        obj = observe(net, view, prefix, tail)
        a, b = scoring.full_terms(net.copy_head, obj)
        raw = scoring.scores(net, obj, a, b)
    require(
        work == dict(denoise=1, logits=4, projected=256),
        "repeated decoder or projection",
    )
    tests = None
    if audit:
        # Only for the audit, supply the original helper with our two pointers
        # and constant equal log odds instead of sequential posterior odds.
        def mutate(lhs, rhs, x, *, audit):
            require(
                lhs is rhs is net
                and audit
                and torch.equal(x[:, :-TARGETS], view[:, :-TARGETS]),
                "prefix was changed during suffix audit",
            )
            return observe(net, x, prefix, tail)

        validate = bind(scoring.audit_one.__wrapped__, encode=mutate, trajectory=equal)
        j = int(obj.redirected.long().argmax())
        result, odds = equal(raw[0], raw[1])
        tests = validate(net, net, view, obj, a, b, j, raw, result, odds)
    return raw, obj.native_pages[0], obj.primary_pages[0], tests


@torch.inference_mode()
def measure(net, ids, prior, ordered, *, tail=SHORT, audit=False):
    require(
        ids.shape == (2, LENGTH if tail == SHORT else 12288)
        and (tail == SHORT or tail == 4096)
        and ids.dtype == torch.long
        and ids.device.type == "cpu"
        and bool(((0 <= ids) & (ids < net.cfg.text_vocab)).all())
        and prior.shape == (2, 18, 8, 32)
        and prior.dtype == np.float32
        and np.isfinite(prior).all()
        and prior.min() >= 0,
        "expected authenticated reciprocal pair",
    )
    offset = ids.size(1) - tail
    # Reuse only the common whole input chunks. The final donor chunk
    # includes a recipient buffer and must be recomputed for each recipient.
    cut = offset - 4096
    scores = np.empty((2, 2, 4, 8, 32), dtype=np.float64)
    masks = np.empty((2, 2, 8), dtype=bool)
    routes = [[None, None, None] for _ in range(2)]
    audits = []
    for source in range(2):
        common = net.commit(ids[source : source + 1, :cut])
        for dest in (source, 1 - source):
            swap = source ^ dest
            view = history(ids, source, dest, tail)
            state = net.commit(view[:, cut:offset], state=common)
            state = net.commit(view[:, offset:-TARGETS], state=state)
            raw, local, global_ids, tests = score(net, view, state, tail, audit)
            if tests is not None:
                audits.append(tests)
            require(
                routes[dest][0] is None or torch.equal(local, routes[dest][0]),
                "distant exchange changed suffix pair",
            )
            routes[dest][0] = local
            routes[dest][1 + swap] = global_ids
            old = 11 if swap else 4
            require(
                np.array_equal(raw[2:], prior[dest, old : old + 2]),
                "native likelihood changed",
            )
            scores[dest, swap] = raw
            masks[dest, swap] = (local != global_ids).any(-1).numpy()
            del state
        del common
    actual = digest([torch.stack(row).tolist() for row in routes])
    require(actual == ordered, "changed global or translated 65K pair")
    return scores, masks, audits
