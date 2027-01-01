"""Strict kernel policy for two fresh workers. No device actions at import."""
import os

from .entry import require, WORKSPACE, DESIGN


def activate(torch):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == WORKSPACE,
            "set the workspace at process creation")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.utils.deterministic.fill_uninitialized_memory = True
    torch.backends.cuda.matmul.allow_tf32 = False


def flags(torch):
    c = torch.backends.cuda
    state = dict(
        design=DESIGN, policy="strict-d2-v1",
        workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        fill=torch.utils.deterministic.fill_uninitialized_memory,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        tf32=c.matmul.allow_tf32, convolution_tf32=torch.backends.cudnn.allow_tf32,
        bf16_reduction=c.matmul.allow_bf16_reduced_precision_reduction,
        gemm=torch.get_float32_matmul_precision(),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), nccl=list(torch.cuda.nccl.version()),
        sdpa=dict(math=c.math_sdp_enabled(), efficient=c.mem_efficient_sdp_enabled(),
                  flash=c.flash_sdp_enabled(), cudnn=c.cudnn_sdp_enabled()),
    )
    validate(state)
    return state


def validate(state):
    expected = dict(
        design=DESIGN, policy="strict-d2-v1", workspace=WORKSPACE,
        deterministic=True, warn_only=False, fill=True, cudnn_deterministic=True,
        cudnn_benchmark=False, tf32=False, gemm="highest",
    )
    require(type(state) is dict and state.keys() == expected.keys() |
            {"convolution_tf32", "bf16_reduction", "cuda", "cudnn", "nccl", "sdpa"},
            "unexpected strict policy")
    require(all(type(state[k]) is type(x) and state[k] == x for k, x in expected.items())
            and type(state["convolution_tf32"]) is type(state["bf16_reduction"]) is bool
            and type(state["cuda"]) is str and len(state["cuda"]) <= 20
            and len(state["cuda"].split(".")) in (2, 3)
            and all(x.isdecimal() for x in state["cuda"].split("."))
            and type(state["cudnn"]) is int and state["cudnn"] > 0
            and type(state["nccl"]) is list and len(state["nccl"]) == 3
            and all(type(x) is int and x >= 0 for x in state["nccl"])
            and type(state["sdpa"]) is dict
            and state["sdpa"].keys() == {"math", "efficient", "flash", "cudnn"}
            and all(type(x) is bool for x in state["sdpa"].values())
            and all(state["sdpa"][k] for k in ("math", "efficient", "flash")),
            "unverified strict policy")


def scans(device, report=None):
    """Exercise actual scan lengths and repeated mask-token gradients on generated data."""
    import torch
    from isolated_vjp.metrics import snapshot, errors

    require(torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled(),
            "strict replay required")
    rng = torch.Generator(device="cpu").manual_seed(42)
    tiny = device.type == "cpu"

    def draw(shape):
        return torch.randn(*shape, generator=rng, device="cpu", dtype=torch.float32).to(device)

    def measured(x, fn, upstream):
        records = []
        for _ in range(3):
            var = x.detach().requires_grad_(True)
            out = fn(var)
            grad, = torch.autograd.grad(out, var, grad_outputs=upstream)
            records.append(tuple(snapshot((t.detach().cpu().contiguous().numpy(),))
                                 for t in (out, grad)))
        return {key: errors(*(r[i] for r in records))
                for i, key in enumerate(("forward", "backward"))}

    result = {}
    for n in (128, 129, 257):
        shape = (1, n, 2, 16 if tiny else 128, 5 if tiny else 65)
        result[str(n)] = measured(draw(shape), lambda x: x.cumsum(1), draw(shape))
        if report is not None:
            report(str(n), result[str(n)])
    width = 16 if tiny else 256
    ids = torch.arange(4096, dtype=torch.long, device=device).remainder(257)
    ids[::32] = 257
    result["embedding"] = measured(draw((258, width)),
                                    lambda x: torch.nn.functional.embedding(ids, x),
                                    draw((4096, width)))
    if report is not None:
        report("embedding", result["embedding"])
    return result
