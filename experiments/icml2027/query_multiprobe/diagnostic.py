"""Fixed CPU development probes with separately evaluated full-search controls."""

from hashlib import sha256

from query_coverage import grade, search
from query_coverage.diagnostic import _encode
from query_replay import binding
from query_replay.binding import require

from . import lookup, summary


def reference(table, planes, prompt, other, vocab):
    import torch

    first, later, edited = search.routes(table, planes, prompt, other, vocab)
    # The common prefix ends just before the earlier recency page. Append
    # the later query page to that prefix for a separate exact lookup.
    common = search.search(table, planes, torch.cat((prompt[:-48], prompt[-16:])), first=False)
    bound = len(first.exhaustive)
    require(
        common.exhaustive == tuple(i for i in later.exhaustive if i < bound),
        "Changed ranks on the common legal pool",
    )
    return dict(first=first, common=common, next=later, edited=edited)


def prior(provenance, reference_events, gpu, path, pin):
    """Reproduce the earlier CLI bytes, including its optional explicit replay commitment."""
    require((path is None) == (pin is None), "Supply both prior artifact and digest")
    coverage, replayed = grade.summarize(reference_events, gpu)
    timing = dict(version="query-timing-dev-v1", primary="selected", **provenance, **replayed)
    replay_sha = sha256(_encode(timing)).hexdigest()
    if path is not None:
        require(
            path.is_file() and not path.is_symlink() and path.stat().st_size <= 262144,
            "Invalid coverage artifact",
        )
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == pin, "Unpinned coverage artifact")
        expected = dict(
            version="query-coverage-dev-v1",
            primary="native_outcome_by_full_rank",
            query_replay_sha256=replay_sha,
            **provenance,
            **coverage,
        )
        require(
            any(
                raw == _encode(dict(expected, verified_prior_sha256=key))
                for key in (replay_sha, None)
            ),
            "Earlier coverage does not reproduce",
        )
    return dict(
        query_replay_sha256=replay_sha,
        verified_coverage_sha256=pin,
        published_domain_counts_match=coverage["published_domain_counts_match"],
        first_reference={k: coverage["domains"][k]["first_reference"] for k in binding.LANGUAGES},
    )


def run(slot, expected, checkpoint, data, *, coverage=None, coverage_sha256=None):
    import torch
    import evaluate
    from architecture import archive
    from data import PANEL

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
        table, cfg, gpu, digest = binding.load(slot, expected, checkpoint)
        planes = archive.projections(cfg.embed_width, cfg.index_seed, table.device)
        events = {k: [] for k in binding.LANGUAGES}
        old = {k: [] for k in binding.LANGUAGES}
        docs = evaluate.panel(data)
        require(tuple(evaluate.DOMAINS[:2]) == binding.LANGUAGES, "Wrong development order")
        for d, name in enumerate(binding.LANGUAGES):
            for j in range(20):
                trials, unused, pos = evaluate.probe(docs[d, j], 16384, j, 4200 + 100 * d + j)
                del unused
                require(trials.shape == (4, 16352), "Invalid development prefix")
                prompt = torch.from_numpy(trials[0].astype("int64"))
                other = torch.from_numpy(trials[3, -8:].astype("int64"))
                bounded = lookup.bounded(table, planes, prompt, other, cfg.text_vocab)
                full = reference(table, planes, prompt, other, cfg.text_vocab)
                events[name].append(summary.event(bounded, full, pos))
                old[name].append(grade.event((full["first"], full["next"], full["edited"]), pos))
                del bounded, full
        provenance = dict(
            slot=slot,
            family=cfg.family,
            split="development",
            step=512,
            span=16384,
            source=binding.SOURCE,
            checkpoint=digest,
            report=expected,
            panel=PANEL,
            torch=str(torch.__version__),
            device="cpu",
            precision="float32",
        )
        return dict(
            version="query-multiprobe-dev-v1",
            primary="reads.next.{singles,cube}.vs_exact.evidence.selected",
            **provenance,
            **prior(provenance, old, gpu, coverage, coverage_sha256),
            **summary.summarize(events),
        )
