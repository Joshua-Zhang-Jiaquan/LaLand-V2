"""Implementation checks on the teacher, initial weights, and stochastic development paths."""

import torch
from training.config import Recipe
from .online import VARIANTS, build, example


def placement():
    result = {}
    for size in ("200m", "1b"):
        for key in ("23", "24"):
            options = dict(
                VARIANTS[key],
                size=size,
                memory="additive",
                adjusted=True,
                correction="surviving",
                decoder="diffusion",
                hierarchy=True,
            )
            if size == "1b":
                options["teacher_dim"] = 640
            recipe = Recipe(
                id="synthetic",
                steps=512,
                model="research",
                teacher_sha256="0" * 64,
                architecture=options,
                router_weight=0.0,
                state_weight=0.01,
            )
            with torch.device("meta"):
                student = recipe.build()
            assert all(p.device.type == "meta" for p in student.parameters())
            result[size + "_" + key] = dict(
                project_device=student.refiner.project.weight.device.type,
                basis_device=student.refiner.target_basis.device.type,
                basis_shape=list(student.refiner.target_basis.shape),
                unequal_buffers=[
                    name for name, v in student.named_buffers() if v.device != student.bos.device
                ],
            )
    return result


def initialization():
    def parameters(key):
        net = build(key)
        mapped = {}
        for name, p in net.named_parameters():
            if not net.cfg.hierarchy and name.startswith("body."):
                _, i, key = name.split(".", 2)
                depth = net.cfg.encoder_layers
                name = (f"encoder.{int(i)}." if int(i) < depth else f"body.{int(i)-depth}.") + key
            mapped[name] = p.detach()
        return mapped

    out = {}
    for a, b in (
        ("08", "09"),
        ("08", "10"),
        ("08", "11"),
        ("09", "10"),
        ("08", "14"),
        ("08", "17"),
        ("17", "21"),
        ("21", "22"),
        ("21", "23"),
        ("23", "24"),
        ("17", "25"),
        ("17", "27"),
        ("21", "28"),
        ("21", "31"),
        ("21", "32"),
        ("21", "33"),
    ):
        left, right = parameters(a), parameters(b)
        common = sorted(k for k in left.keys() & right.keys() if left[k].shape == right[k].shape)
        changed = [k for k in common if not torch.equal(left[k], right[k])]
        out[a + "_" + b] = dict(shared=len(common), changed=changed)
    return out


def teacher():
    model = build("24")
    rows, _, target = example(model)
    assert target.requires_grad
    opts = dict(segment=64, group=2, ck=True, seeds=[117, 118, 119, 120])
    params = tuple(p for p in model.parameters() if p.requires_grad)

    def run(y):
        out = model(*rows, teacher=y, **opts)
        ce = torch.autograd.grad(out[0].sum(), params, allow_unused=True, retain_graph=True)
        aux = torch.autograd.grad(out[3].sum(), (*params, y), allow_unused=True)
        assert aux[-1] is None
        flatten = lambda grad: torch.cat([g.flatten() for g in grad if g is not None])
        return out[0].detach(), out[3].detach(), flatten(ce), flatten(aux)

    actual = run(target)
    alternate = run(target.detach().flip(1).requires_grad_(True))
    return {
        name: float((a - b).abs().max())
        for name, a, b in zip(
            ("token_ce", "aux", "ce_gradient", "aux_gradient"), actual, alternate, strict=True
        )
    }


@torch.no_grad()
def causality(key, cut=131, seed=210100):
    """Perturb a scored position and every later clean token, then compare live prediction."""
    model = build(key).eval()
    x = example(model)[0][0][:1]
    block, slot = divmod(cut, 32)
    clean = x.clone()
    clean[:, cut:] = (clean[:, cut:] + 1) % model.cfg.text_vocab

    def parallel(ids):
        y = ids.reshape(1, -1, 32)
        rot = model.rotation(y, 0)
        plan, bank, chosen, _, _ = model.prepare(y, rot, False, False, seeds=seed)
        ar = model.cfg.decoder == "ar"
        noisy = y.clone()
        if not ar:
            noisy[:, :, slot:] = model.cfg.mask_id
        t = y.new_full(y.shape[:2], 1 if ar else 4 - slot // 8)
        h, _, _ = model.denoise(noisy, t, rot, plan, bank)
        logits = model.score_slots(h, bank, (slice(None), block, slot))
        return plan[:, block], chosen[:, block], logits

    base, altered = parallel(x), parallel(clean)
    assert all(torch.equal(a, b) for a, b in zip(base, altered, strict=True))
    offset = 32 * block
    past = model.commit(x[:, :offset], seeds=seed)
    first, _, pair, _ = model.predict(past, generate=False, prefix=x[:, offset:cut], seed=seed)
    assert torch.equal(pair, base[1])
    return dict(
        max_abs_future_effect=float((base[2] - altered[2]).abs().max()),
        max_abs_live_error=float((first - base[2]).abs().max()),
    )
