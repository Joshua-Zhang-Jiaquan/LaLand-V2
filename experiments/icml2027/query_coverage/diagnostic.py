"""Run one CPU table and one development probe at a time."""

from hashlib import sha256
import json

from query_replay import binding

from . import grade, search


def _encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _unique(pairs):
    obj = dict(pairs)
    binding.require(len(obj) == len(pairs), "Repeated replay field")
    return obj


def verify_prior(prior, path, pin):
    """Bind the original CLI serialization and optionally an independent saved replay."""
    encoded = _encode(prior)
    binding.require((path is None) == (pin is None), "Provide prior replay and pin together")
    if path is not None:
        binding.require(
            path.is_file() and not path.is_symlink() and path.stat().st_size <= 262144,
            "Invalid replay file",
        )
        raw = path.read_bytes()
        binding.require(
            sha256(raw).hexdigest() == pin
            and _encode(json.loads(raw, object_pairs_hook=_unique)) == encoded,
            "Different prior replay",
        )
    return sha256(encoded).hexdigest()


def run(slot, expected, checkpoint, data, *, prior=None, prior_sha256=None):
    import torch
    import evaluate
    from architecture import archive
    from data import PANEL

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
        table, cfg, gpu, pin = binding.load(slot, expected, checkpoint)
        planes = archive.projections(cfg.embed_width, cfg.index_seed, table.device)
        docs = evaluate.panel(data)
        binding.require(
            tuple(evaluate.DOMAINS[:2]) == binding.LANGUAGES, "Unexpected development order"
        )
        events = {k: [] for k in binding.LANGUAGES}
        for d, language in enumerate(binding.LANGUAGES):
            for j in range(20):
                trials, unused, position = evaluate.probe(docs[d, j], 16384, j, 4200 + 100 * d + j)
                del unused
                binding.require(trials.shape == (4, 16352), "Unexpected prompt shape")
                prompt = torch.from_numpy(trials[0].astype("int64"))
                other = torch.from_numpy(trials[3, -8:].astype("int64"))
                routes = search.routes(table, planes, prompt, other, cfg.text_vocab)
                events[language].append(grade.event(routes, position))
                del routes

        provenance = dict(
            slot=slot,
            family=cfg.family,
            split="development",
            step=512,
            span=16384,
            source=binding.SOURCE,
            checkpoint=pin,
            report=expected,
            panel=PANEL,
            torch=str(torch.__version__),
            device="cpu",
            precision="float32",
        )
        summary, replayed = grade.summarize(events, gpu)
        reference = dict(
            version="query-timing-dev-v1", primary="selected", **provenance, **replayed
        )
        digest = verify_prior(reference, prior, prior_sha256)
        return dict(
            version="query-coverage-dev-v1",
            primary="native_outcome_by_full_rank",
            query_replay_sha256=digest,
            verified_prior_sha256=prior_sha256,
            **provenance,
            **summary,
        )
