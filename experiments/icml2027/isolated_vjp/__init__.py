"""On-rank repeatability checks. Importing this package does not load Torch or probe hardware."""
from contextlib import contextmanager, nullcontext

from .metrics import errors, snapshot

__all__ = ["run", "run_cpu"]
SEED = 42
REPEATS = 3
MODES = ("default", "deterministic", "math", "deterministic_math")


def _addresses(blocks, repeated):
    """Return recent and historical page requests for cut two, all strictly causal."""
    rows = []
    for j in range(blocks):
        pos = 2 * (blocks + j)
        first = 2 * (j % 2 if repeated else j)
        # Skip the page already requested as the first block's recent page.
        second = first + 1 + int(first + 1 == 2 * blocks - 1)
        rows.append((pos - 1, first, second))
    return rows


@contextmanager
def _settings(torch, mode):
    if mode not in MODES:
        raise ValueError("unknown diagnostic mode")
    enabled = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(mode.startswith("deterministic"), warn_only=False)
        attention = torch.nn.attention
        scope = (attention.sdpa_kernel([attention.SDPBackend.MATH])
                 if mode.endswith("math") else nullcontext())
        with scope:
            yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


def _backend(node):
    """Best-effort graph observation. Never change dispatch to observe dispatch."""
    stack, seen = [node], set()
    result = "unknown"
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        name = type(fn).__name__.lower()
        if "attention" in name:
            for kind in ("cudnn", "flash", "efficient"):
                if kind in name:
                    return kind
        if "bmmbackward" in name:
            result = "decomposed"
        stack.extend(parent for parent, _ in fn.next_functions)
    return result


def _cases(torch, device, tiny):
    from architecture.archive import Pages
    from controls.attention import banded

    n, window, tile, width = (256, 32, 8, 8) if tiny else (4096, 256, 128, 64)
    rng = torch.Generator(device="cpu").manual_seed(SEED)

    def draw(*shape):
        x = torch.randn(shape, device="cpu", dtype=torch.float32, generator=rng)
        return x.to(device=device, dtype=torch.bfloat16)

    def attention(q, k, v):
        return banded(q, k, v, window, tile)

    for case, past in (("attention_initial", 0), ("attention_carry", window - 1)):
        q = draw(1, 2, n, width)
        k, v = (draw(1, 2, n + past, width) for _ in range(2))
        yield case, attention, (q, k, v), draw(1, 2, n, width)

    blocks = n // 32
    data = draw(1, 4 * blocks, 2, 16, width)
    vector = draw(1, blocks, 2, 48, width)
    for case, repeat in (("pages_unique", False), ("pages_repeated", True)):
        ids = torch.tensor([_addresses(blocks, repeat)], device=device, dtype=torch.long)

        def read(x, ids=ids):
            return Pages((x,)).token_read(ids)

        yield case, read, (data,), vector


def _sample(torch, fn, inputs, upstream):
    def host(values):
        if any(x.dtype != torch.bfloat16 for x in values):
            raise ValueError("unexpected VJP precision")
        return snapshot(tuple(x.detach().cpu().float().contiguous().numpy() for x in values))

    leaves = tuple(x.detach().requires_grad_(True) for x in inputs)
    with torch.autocast(upstream.device.type, dtype=torch.bfloat16, cache_enabled=False):
        output = fn(*leaves)
    backend = _backend(output.grad_fn) if len(leaves) == 3 else "page_read"
    grads = torch.autograd.grad(output, leaves, grad_outputs=upstream)
    return backend, dict(forward=host((output,)), backward=host(grads))


def _observe(torch, fn, inputs, upstream):
    records, default = {}, None
    for mode in MODES if len(inputs) == 3 else MODES[:2]:
        with _settings(torch, mode):
            try:
                samples = [_sample(torch, fn, inputs, upstream) for _ in range(REPEATS)]
            except RuntimeError as exc:
                # A strict mode may have no implementation. Do not retry in warn-only
                # mode or turn unrelated runtime, allocator or CUDA failures into data.
                message = str(exc).lower()
                workspace = "cublas_workspace_config" in message
                unavailable = ("deterministic implementation" in message or
                               "does not support deterministic" in message)
                if not (mode.startswith("deterministic") and "deterministic" in message
                        and (workspace or unavailable)):
                    raise
                reason = "workspace" if workspace else "determinism"
                records[mode] = dict(status="unsupported", reason=reason)
                continue
        first = samples[0][1]
        report = dict(status="ok", backends=sorted({backend for backend, _ in samples}))
        if mode.endswith("math") and set(report["backends"]) & {"cudnn", "flash", "efficient"}:
            raise RuntimeError("fused SDPA in math-only mode")
        for key in first:
            report[key] = errors(*(item[key] for _, item in samples))
        if mode == "default":
            default = first
        else:
            report["vs_default"] = {k: errors(default[k], first[k]) for k in first}
        records[mode] = report
        del samples
    return records


def _run(torch, device, tiny):
    if (torch.get_num_threads() != 1 or torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled(device.type)):
        raise ValueError("run on one CPU thread outside inference and autocast scopes")
    with torch.enable_grad():
        cases = {name: _observe(torch, fn, inputs, upstream)
                 for name, fn, inputs, upstream in _cases(torch, device, tiny)}
    return dict(version="isolated-vjp-v1", device=device.type, tiny=tiny, seed=SEED,
                repeats=REPEATS, cases=cases,
                complete=all(r["status"] == "ok" for c in cases.values() for r in c.values()))


def run(device):
    """Run only on the current explicitly selected CUDA device, on its default stream."""
    import torch

    if not (isinstance(device, torch.device) and device.type == "cuda" and device.index is not None
            and torch.cuda.is_initialized() and torch.cuda.current_device() == device.index
            and torch.cuda.current_stream(device) == torch.cuda.default_stream(device)
            and torch.cuda.is_bf16_supported(including_emulation=False)):
        raise ValueError("select the indexed BF16 CUDA device before calling run")
    return _run(torch, device, False)


def run_cpu():
    """Exercise the same comparison with small generated BF16 CPU tensors."""
    import torch

    return _run(torch, torch.device("cpu"), True)
