"""Length and numerical preflight on a reduced configuration. No quality claims."""

import torch
from model import tiny, LaLaLanD, corruption
from evaluate import language


def check():
    torch.manual_seed(42)
    x = torch.randint(0, 96, (1, 16384))
    for adj in (False, True):
        torch.manual_seed(1)
        m = LaLaLanD(tiny(adj))
        opt = torch.optim.AdamW(m.parameters(), lr=0.0003)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            loss, route, mass = m(x, *corruption(x, torch.zeros_like(x, dtype=torch.bool), 38))
            cost = loss / 16384 + 0.05 * route
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            measure = language(m, x)
            first, y, ids, _ = m.predict(m.commit(x[:, :-32]))
            assert torch.isfinite(first).all() and y.size(1) == 32 and (ids >= 0).all()
        opt.zero_grad(set_to_none=True)
        batch = x.expand(4, -1).contiguous()
        linked = torch.zeros_like(batch, dtype=torch.bool)
        linked[3, 128:132] = True
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            terms = m(batch, *corruption(batch, linked, 290), policy=(1, 1024, 56))
            combined = terms[0][:3].mean() * 0.99 + terms[0][-1] * 0.01 / 4 + terms[1].mean() * 0.05
        combined.backward()
        assert torch.isfinite(combined) and all(
            torch.isfinite(p.grad).all() for p in m.parameters()
        )
        print("packed 4 x 16K BF16 backward passed")
        print(
            "16K preflight",
            adj,
            float(cost.detach()),
            float(mass.detach()),
            float(norm),
            measure,
            flush=True,
        )


if __name__ == "__main__":
    check()
