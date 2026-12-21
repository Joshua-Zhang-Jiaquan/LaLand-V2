"""The supplied Nex-N3 runbook, plus dimension-reduced presets for local testing."""

import json
from pathlib import Path


def recipe(size="1b"):
    c = json.loads(Path(__file__).with_name("recipe.json").read_text())
    c["size"] = size
    if size == "1b":
        return c
    if size not in ("tiny", "pilot"):
        raise ValueError(size)
    tiny = size == "tiny"
    # width, layers, head dim, FFN, head counts per decay band
    specs = (
        [(32, 2, 8, 64, [1] * 4), (16, 4, 8, 32, [1, 0, 0, 1]), (24, 3, 8, 48, [1, 1, 0, 1])]
        if tiny
        else [
            (768, 18, 64, 2560, [3] * 4),
            (384, 4, 64, 1152, [2, 1, 1, 2]),
            (512, 3, 64, 1664, [2] * 4),
        ]
    )
    for key, (d, n, h, f, bands) in zip(("backbone", "denoiser", "decoder"), specs):
        c[key].update(
            width=d,
            heads=d // h,
            layers=n,
            head_dim=h,
            ffn_width=f,
            decay_band_head_counts=bands,
            gate_ranks=dict(zip("fbgwq", [2, 2, 4, 8, 0] if tiny else [32, 32, 64, 128, 0])),
        )
    c["reader"].update(tap_layer_1_based=1 if tiny else 15, probe_width=32 if tiny else 512)
    c["reader"]["P_shape"][1] = c["reader"]["probe_width"]
    if tiny:
        c["backbone"]["vocab"] = c["training"]["data"]["tokenizer"]["vocab"] = 512
        c["reader"].update(
            tap_head_ids_0_based=list(range(4)),
            prefix_probes=6,
            readout_width=16,
            denoised_coordinates=8,
            P_shape=[16, 32],
        )
        c["history"].update(
            recent_retained_min_when_full=8,
            recent_capacity=16,
            archive_pages=16,
            local_key=8,
            local_value=16,
            remote_key=8,
            remote_code=8,
            query_width=8,
            attention_queries=2,
            archive_top_pages=2,
        )
        c["denoiser"].update(sample_width=8, timestep_features=8)
        c["decoder"]["slot_input_width"] = 16
    del c["parameters"], c["stream_bytes"]
    return c
