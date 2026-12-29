"""Four prefix-conditioned plans from a single frozen S21 reader and tied trajectory."""

from types import SimpleNamespace

import torch
from torch.utils._pytree import tree_leaves

from architecture import network
from architecture.refinement import Refinement

ARMS = ("bypass", "project", "one", "two")


class _View:
    """Delegate native preparation, observing only the local refiner's prefix inputs."""

    def __init__(self, model):
        self.model = model
        self.inputs = []

    def __getattr__(self, name):
        return getattr(self.model, name)

    def refiner(self, plan, bank, _clean, past, _seeds, offset, teacher, rounds):
        if self.inputs or past is not None or teacher is not None or rounds is not None:
            raise ValueError("expected one local two-round trajectory")
        self.bypass = plan
        ref = self.model.refiner

        def observe(z, cond, angle):
            # The two cell inputs are the native pooled condition and the first iterate.
            self.inputs.append(z)
            return ref.cells[0](z, cond, angle)

        local = SimpleNamespace(
            cfg=ref.cfg,
            project=ref.project,
            exact=ref.exact,
            cells=(observe,),
            norm=ref.norm,
            output=ref.output,
        )
        # Keep clean encoder features and latent carry outside this branch.
        return Refinement.forward(local, plan, bank, None, None, None, offset, None)


def _check(model, blocks, rot, past, seed, read_only):
    if not torch.is_inference_mode_enabled() or (
        torch.is_autocast_enabled("cpu") and torch.get_autocast_dtype("cpu") != torch.bfloat16
    ):
        raise ValueError("use inference_mode with native FP32 or CPU BF16 autocast")
    if type(model) is not network.Model or any(m.training for m in model.modules()):
        raise ValueError("expected a native evaluation model")
    c = model.cfg
    if not (
        c.retrieval == "lexical"
        and c.copy_dim == 64
        and c.hierarchy
        and c.adjusted
        and c.memory == "additive"
        and c.correction == "surviving"
        and c.decoder == "diffusion"
        and c.refinement == "deterministic"
        and c.location == "local"
        and c.tied
        and c.rounds == 2
        and type(model.refiner) is Refinement
        and model.refiner.cfg == c
        and len(model.refiner.cells) == 1
        and model.copy_head is not None
    ):
        raise ValueError("expected S21 local tied lexical refinement")
    if any(
        p.requires_grad or not p.is_cpu or p.dtype != torch.float32
        for p in (*model.parameters(), *model.buffers())
    ):
        raise ValueError("freeze all CPU FP32 weights")
    if any(torch.is_tensor(t) and not t.is_cpu for t in tree_leaves((blocks, rot, past, seed))):
        raise ValueError("CPU inputs only")
    if not (
        type(read_only) is bool
        and torch.is_tensor(blocks)
        and blocks.dtype == torch.long
        and blocks.ndim == 3
        and blocks.size(-1) == 32
        and blocks.numel()
        and isinstance(rot, (tuple, list))
        and len(rot) == 2
        and all(
            torch.is_tensor(r)
            and r.dtype == torch.float32
            and r.shape == (1, blocks.size(1), 1, 32, c.dh // 2)
            for r in rot
        )
        and (
            past is None
            or (
                type(past) is network.Carry
                and past.latent is None
                and past.last.size(0) == len(blocks)
            )
        )
    ):
        raise ValueError("expected aligned blocks and matching local carry")
    offset = 0 if past is None else past.keys.size(1) * 16
    if (
        offset + blocks.size(1) * 32 > c.max_seq
        or (read_only and blocks.size(1) != 1)
        or (not read_only and ((blocks < 0) | (blocks >= c.text_vocab)).any())
    ):
        raise ValueError("expected a single read-only query or clean suffix within context")


def prepare(model, blocks, rot, past, *, seed=None, read_only=False):
    """Return four [B,S,32,D] plans, one post-copy bank and pair, and [B,S] RMS values.

    The supplied carry is read-only. Discard the prospective suffix carry from prepare.
    Deterministic cells ignore seeds and angles, so the first iterate equals native R=1.
    """
    _check(model, blocks, rot, past, seed, read_only)
    view = _View(model)
    two, bank, pair = network.Model.prepare(
        view, blocks, rot, training_labels=False, past=past, seeds=seed, read_only=read_only
    )[:3]
    ref = model.refiner
    bypass = view.bypass
    project, one = (bypass + ref.output(ref.norm(z)) for z in view.inputs)
    plans = dict(bypass=bypass, project=project, one=one, two=two)

    def rms(a, b=None):
        # Keep just one full-size FP64 temporary, owned by this reduction.
        delta = a.to(dtype=torch.float64, copy=True)
        if b is not None:
            delta.sub_(b)
        return delta.square_().mean((-2, -1)).sqrt()

    diagnostics = dict(
        project_rms=rms(project, bypass),
        first_rms=rms(one, project),
        second_rms=rms(two, one),
        plan_rms=rms(bypass),
    )
    return plans, bank, pair, diagnostics
