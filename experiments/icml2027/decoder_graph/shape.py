"""CPU shape and finite-output check for the full isolated decoder. No timing."""

import json

import torch
from .body import Body, fixture, shared, require


def forward_check():
    require(torch.get_num_threads() == 1, "use one thread")
    model = Body("200m")
    shape = [1, 128, 32, 640]
    parameters = sum(v.numel() for v in model.parameters())
    require(len(model.body) == 28 and parameters == 134730880, "unexpected decoder")
    sizes = []
    with torch.no_grad():
        for i in (0, 1):
            cut = fixture(model, i)
            require(
                cut.x.device.type == "cpu" and list(cut.x.shape) == shape,
                "expected CPU inputs",
            )
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                out, mass = model(
                    cut.x,
                    (cut.cos, cut.sin),
                    (cut.state, cut.keys, cut.values, shared.Layout(*cut[6:9])),
                )
            require(
                list(out.shape) == shape
                and all(
                    t.dtype == torch.float32 and torch.isfinite(t).all()
                    for t in (out, mass)
                ),
                "invalid decoder outputs",
            )
            sizes.append(sum(t.numel() * t.element_size() for t in cut))
    require(sizes == [35340416] * 2, "unexpected input storage")
    return dict(
        device="cpu",
        decoder_parameters=parameters,
        layers=len(model.body),
        examples=2,
        input_bytes=sizes,
        hidden_shape=shape,
        finite=True,
        synthetic=True,
        backward=False,
        cuda_capture=False,
    )


if __name__ == "__main__":
    print(json.dumps(forward_check(), indent=2, sort_keys=True))
