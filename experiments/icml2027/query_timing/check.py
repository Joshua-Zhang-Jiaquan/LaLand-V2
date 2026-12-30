"""Trace the sparse and hybrid controls on generated CPU inputs only."""

import json


def query_span(label):
    """Absolute half-open interval of the query page used to predict this label."""
    if type(label) is not int or label <= 32:
        raise ValueError("a preceding query page is required")
    start = ((label - 1) // 32) * 32
    return start - 16, start


def require(ok):
    if not ok:
        raise ValueError("unexpected control route or score")


def _fixture(family):
    import torch
    import controls

    # Keep the production router dimension, seed, head counts, pages and blocks.
    # Uniform attention makes a local path to the readout explicit.
    cfg = controls.preset(
        "tiny", family, layers=1, embed_width=256, d_model=40, n_heads=10, kv_heads=2
    )
    with torch.random.fork_rng(devices=[]):
        model = controls.build_model(cfg).eval()
    for parameter in model.parameters():
        parameter.zero_()
    model.table.weight[[1, 16], 1] = 1
    model.table.weight[2:9, 0] = 1
    model.table.weight[9:16, 0] = -1
    model.projection.weight[:2, :2] = torch.eye(2)
    model.final.weight.fill_(1)
    layer = model.layers[0]
    layer.pre.weight.fill_(1)
    layer.qkv.weight[cfg.d_model + cfg.kv_heads * cfg.dh, 0] = 1
    layer.out.weight[0, 0] = 1

    # Both histories contain both keys. The final ID of each key is identical.
    keys = torch.arange(2, 16).view(2, 7)
    keys = torch.cat((keys, keys.new_full((2, 1), 16)), 1)
    ids = keys.new_ones((2, 320))
    for key, page in zip(keys, (0, 8), strict=True):
        ids[:, 16 * page : 16 * page + 8] = key
    return model, ids, keys


def _read(model, state, prefix=None):
    import torch

    diag = {}
    logits, _, pages, _ = model.predict(state, generate=False, prefix=prefix, diagnostics=diag)
    require(torch.isfinite(logits).all().item() and torch.equal(pages, diag["selected"][:, 0]))
    return logits, diag


def _check_targets(diag):
    # The matching historical pages have cosine one. The background has a
    # different direction. Both pages are eligible even in the earlier query.
    for i, page in enumerate((0, 8)):
        require(page in diag["candidates"][i, 0].tolist())
        require(diag["shortlist"][i, 0, 0].item() == page)
        require(diag["selected"][i, 0, 0].item() == page)
        require(diag["regions"][i, 0, 0].item() == page // 8)


def measure(family, *, split=False):
    """Exercise commit and predict using one common first ID for the second read."""
    import torch

    require(family in ("sparse", "hybrid"))
    with torch.no_grad():
        model, base, keys = _fixture(family)
        inputs = base.clone()
        inputs[:, -8:] = keys
        # A split inside the last block opens its route before either key arrives.
        if split:
            state = model.commit(inputs[:, -11:], model.commit(inputs[:, :-11]))
        else:
            state = model.commit(inputs)
        logits, first = _read(model, state)
        for k in ("candidates", "shortlist", "selected", "regions"):
            require(torch.equal(first[k][0], first[k][1]))
        require(logits[0, 2].item() > 0 > logits[1, 2].item())
        _, second = _read(model, state, prefix=inputs.new_ones((2, 1)))
        _check_targets(second)

        # Move the same edit one block earlier. It now controls the first route.
        earlier = base.clone()
        earlier[:, -40:-32] = keys
        _, moved = _read(model, model.commit(earlier))
        _check_targets(moved)

        # Same last embedding and no cross-token residual once attention is muted.
        model.layers[0].out.weight.zero_()
        muted, _ = _read(model, model.commit(inputs))
        require(torch.equal(muted[0], muted[1]))
    return dict(
        first_route_unchanged=True,
        first_logits_changed=True,
        same_logits_when_attention_muted=True,
        second_route_follows_key=True,
        earlier_edit_changes_first_route=True,
    )


if __name__ == "__main__":
    z = 16384 - 32
    report = {name: measure(name) for name in ("sparse", "hybrid")}
    report["aligned_16k_query_spans"] = [query_span(z), query_span(z + 1)]
    print(json.dumps(report, sort_keys=True, indent=2))
