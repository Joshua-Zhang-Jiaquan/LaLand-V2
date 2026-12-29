"""Small independent PyTorch operator and live-score storage traces on CPU."""

from collections import Counter
import torch
from torch.nn import functional as F
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

import architecture
from .buffered import buffered_ce, chunks


def mismatch(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("mismatched tensors")
    width = {2: torch.int16, 4: torch.int32}[x.element_size()]
    return int((x.view(width) != y.view(width)).sum())


class Observe(TorchDispatchMode):
    """No activation is retained by the observer beyond ordinary autograd lifetime."""

    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.phase = "forward"
        self.saved = {}
        self.live = {}
        self.calls = Counter()
        self.bytes = Counter()
        self.peak = 0
        self.work = Counter()

    def score(self, t):
        return torch.is_tensor(t) and t.ndim == 2 and t.size(1) == self.vocab

    def pack(self, t):
        if self.score(t):
            s = t.untyped_storage()
            self.saved[StorageWeakRef(s)] = s.nbytes()
        return t.detach()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func._schema.name.split("::")[-1]
        phase = "replay" if self.phase == "backward" and torch.is_grad_enabled() else self.phase
        if name in ("mm", "bmm"):
            self.work[phase] += 2 * out.numel() * args[0].size(-1)
        if self.score(out):
            s = out.untyped_storage()
            self.live[StorageWeakRef(s)] = s.nbytes()
            self.live = {k: v for k, v in self.live.items() if not k.expired()}
            self.peak = max(self.peak, sum(self.live.values()))
            if name in (
                "_log_softmax",
                "_log_softmax_backward_data",
                "nll_loss_backward",
                "zeros",
            ):
                self.calls[name] += 1
                self.bytes[name] += out.numel() * out.element_size()
        return out

    def report(self):
        return dict(
            saved_score_bytes=sum(self.saved.values()),
            peak_live_score_bytes=self.peak,
            observed_output_bytes=dict(self.bytes),
            observed_calls=dict(self.calls),
            mm_flops=dict(self.work),
        )


def compare_scores(rows=256, vocab=4097, tile=32, seed=131):
    """Measure retained logits or log probabilities without the model body."""
    torch.manual_seed(seed)
    x = torch.randn(rows, vocab, dtype=torch.bfloat16, requires_grad=True)
    y = torch.randint(vocab, (rows,))
    upstream = torch.randn(rows)
    summary = {}
    for mode in ("original", "native", "anchor"):
        ops = Observe(vocab)
        with ops:
            with torch.autograd.graph.saved_tensors_hooks(ops.pack, lambda t: t):
                # Clone models a fresh output projection. The original input
                # fixture is allocated before tracing and is excluded.
                result = (
                    F.cross_entropy(x.clone().float(), y, reduction="none")
                    if mode == "original"
                    else buffered_ce(x.clone(), y, tile, mode)
                )
            ops.phase = "backward"
            grad = torch.autograd.grad(result, x, upstream)[0]
        if mode == "original":
            expected, reference = result.detach(), grad
        summary[mode] = dict(
            **ops.report(),
            loss_bit_differences=mismatch(result, expected),
            gradient_bit_differences=mismatch(grad, reference),
        )
    return dict(rows=rows, vocab=vocab, tile=tile, methods=summary)


def head_case(mode, keep, chunk=32, tile=8, n=167):
    """Trace native production CE calls and the experimental replacement."""
    torch.manual_seed(107)
    cfg = architecture.preset("tiny", text_vocab=1031, vocab_size=1036, mask_id=1035)
    model = architecture.build_model(cfg)
    h = torch.randn(n, cfg.d_model, dtype=torch.bfloat16, requires_grad=True)
    target = torch.randint(cfg.text_vocab, (n,))
    upstream = torch.randn(n)
    ops = Observe(cfg.text_vocab)
    with ops:
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            score = chunks(
                model, h, target, chunk=chunk, retained_chunks=keep, mode=mode, tile=tile
            )
        ops.phase = "backward"
        grad = torch.autograd.grad(
            score, (h, model.projection.weight, model.table.weight), upstream
        )
    expected = 2 * cfg.embed_width * (cfg.d_model + cfg.text_vocab)
    repeat = max(n - keep * chunk, 0)
    counts = ops.report()["mm_flops"]
    if (
        counts.get("forward") != expected * n
        or counts.get("backward") != 2 * expected * n
        or counts.get("replay", 0) != expected * repeat
    ):
        raise ValueError("unexplained vocabulary projection count")
    return dict(
        rows=n,
        chunk=chunk,
        tile=tile,
        vocab=cfg.text_vocab,
        retained_chunks=keep,
        replayed_rows=repeat,
        mm_flops=counts,
    ), (score.detach(), *grad)


def compare_head():
    base, expected = head_case("original", 2)
    records = {"original": base}
    for name in ("native", "anchor"):
        record, observed = head_case(name, 4)
        diff = [mismatch(a, b) for a, b in zip(observed, expected, strict=True)]
        records[name] = dict(
            **record,
            bit_differences=dict(
                zip(("loss", "hidden", "projection", "table"), diff, strict=True)
            ),
        )
    return records


def shortcut():
    """Diagnostic for the discarded algebraic shortcut, never dispatched by chunks()."""
    torch.manual_seed(1432)
    x = torch.randn(8, 248070).bfloat16().requires_grad_(True)
    y = torch.randint(x.size(1), (len(x),))
    y[:4] = x.argmax(1)[:4]
    g = torch.randn(len(x))
    ref = F.cross_entropy(x.float(), y, reduction="none")
    exact = torch.autograd.grad(ref, x, g)[0]
    with torch.no_grad():
        alt = x.float().log_softmax(-1).exp_().mul_(g[:, None])
        alt[torch.arange(len(x)), y] -= g
        alt = alt.bfloat16()
        bad = int((alt != exact).sum())
    return dict(
        cells=x.numel(),
        numerical_disagreements=bad,
        max_absolute=float((alt.float() - exact.float()).abs().max()),
    )


def refiner():
    """Inspect a single real-width local refinement module on one synthetic block."""
    from architecture.refinement import Refinement
    from . import projection

    torch.manual_seed(437)
    cfg = architecture.preset(
        "200m",
        retrieval="lexical",
        supervision="none",
        refinement="deterministic",
        rounds=2,
        copy_dim=64,
    )
    block = Refinement(cfg)
    plan = torch.randn(1, 1, 32, cfg.d_model, dtype=torch.bfloat16, requires_grad=True)
    values = torch.randn(1, 1, cfg.kv_heads, 48, cfg.dh, dtype=torch.bfloat16, requires_grad=True)
    bank = (None, None, values, torch.ones(1, 1, 48, dtype=torch.bool), None)
    observe = Observe(-1)
    with observe:
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            y, *_ = block(plan, bank, None, None, None, 0, None)
        observe.phase = "backward"
        grad = torch.autograd.grad(y.sum(), (plan, values, *block.parameters()))
    if not all(torch.isfinite(v).all() for v in grad):
        raise ValueError("invalid local derivative")
    work = observe.report()["mm_flops"]
    per_position = sum(work.values()) // 32
    if (
        per_position * projection.N != projection.refiner()
        or work["backward"] != 2 * work["forward"]
    ):
        raise ValueError("local-state work does not match observed contractions")
    return dict(mm_and_bmm_flops=work, positions=32, matrix_per_position=per_position)
