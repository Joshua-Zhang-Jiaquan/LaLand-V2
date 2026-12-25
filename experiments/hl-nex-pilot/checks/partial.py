import torch

from laland.hl_config import recipe
from laland.hl_model import retained_layers, run, stack

torch.set_num_threads(1)
torch.manual_seed(42)
assert retained_layers(32 * 1024, 8, 4096, 768, 16) == 1
assert retained_layers(32 * 1024, 16, 4096, 768, 16) == 0
layers = stack(recipe("tiny"), "low", 4)
x = torch.randn(3, 97, 32, requires_grad=True)


def call(n):
    calls = []
    hooks = [layer.register_forward_pre_hook(lambda mod, args: calls.append(1)) for layer in layers]
    y, _ = run(layers, x, None, False, retain=n)
    grads = torch.autograd.grad(y.square().mean(), (x, *layers.parameters()))
    for h in hooks:
        h.remove()
    print("retention", n, "layer forward calls including replay", len(calls))
    assert len(calls) == 8 - n
    return [y.detach(), *grads]


base = call(0)
for retain in [1, 2, 4]:
    for a, b in zip(base, call(retain), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
print("Partial activation retention verified")
