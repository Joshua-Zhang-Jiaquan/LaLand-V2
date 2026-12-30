"""Fixed layer and CE retention choices for generated streamed training rows."""

from architecture import network
from confirmation_training.binding import bind
from data import check


# Counts are prefix lengths in execution order. None selects the entire sequence.
_KEEP = {
    "native": (0, 0),
    "cast": (0, 0),
    "ce2": (0, 2),
    "layer1": (1, 0),
    "local": (1, 2),
    "head": (0, None),
    "body": (None, 0),
    "both": (None, None),
}
SCHEDULES = tuple(_KEEP)


class Policy:
    """The caller owns the row cast and the original segment and group checkpoints."""

    def _retention(self):
        name = getattr(self, "schedule", None)
        check(type(name) is str and name in SCHEDULES, "unknown retention schedule")
        layers, chunks = _KEEP[name]
        encoder = len(self.encoder)
        if layers is None:
            layers = encoder + len(self.body)
        return min(encoder, layers), max(0, layers - encoder), chunks

    def _segment(self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy):
        c = self.cfg
        check(
            self.training and ck is True and policy is None and ids.size(0) == 1,
            "expected one checkpointed stream without packed retention",
        )
        check(
            c.retrieval == "lexical"
            and c.supervision == "none"
            and c.memory == "additive"
            and c.correction == "surviving"
            and c.adjusted is True
            and c.copy_dim == 64
            and c.refinement == "deterministic"
            and c.location == "local"
            and c.rounds == 2
            and (c.decoder, c.hierarchy) in (("diffusion", True), ("ar", False)),
            "unexpected replay configuration",
        )
        # A segment checkpoint can reenter this method before a previous call
        # completes. Each invocation needs its own ordinal, even on early exit.
        _, _, limit = self._retention()
        ordinal = 0

        def visit(fn, features, targets, cache, *, use_reentrant, preserve_rng_state):
            nonlocal ordinal
            check(
                fn == self._ce
                and cache is None
                and use_reentrant is False
                and preserve_rng_state is False,
                "unexpected CE checkpoint",
            )
            keep = limit is None or ordinal < limit
            ordinal += 1
            if keep:
                return fn(features, targets, cache)
            return network.checkpoint(
                fn, features, targets, cache, use_reentrant=False, preserve_rng_state=False
            )

        segment = bind(network.Model._segment, checkpoint=visit)
        return segment(
            self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy
        )

    def prepare(
        self,
        blocks,
        rot,
        ck=False,
        training_labels=True,
        past=None,
        *,
        keep_encoder=0,
        seeds=None,
        teacher=None,
        streamed=False,
    ):
        check(
            ck is True and streamed is True and training_labels is True and keep_encoder == 0,
            "unexpected encoder retention",
        )
        encoder, _, _ = self._retention()
        return super().prepare(
            blocks,
            rot,
            ck,
            training_labels,
            past,
            keep_encoder=encoder,
            seeds=seeds,
            teacher=teacher,
            streamed=streamed,
        )

    def denoise(self, noisy, t, rot, plan, bank, ck=False, keep_body=0, streamed=False):
        check(ck is True and streamed is True and keep_body == 0, "unexpected body retention")
        _, body, _ = self._retention()
        return super().denoise(noisy, t, rot, plan, bank, ck, body, streamed)
