from pathlib import Path
import runpy

import pytest
import torch

from cycle_three.model import Model, preset
from evaluation.development import score_suffix


Suffix = runpy.run_path(
    str(Path(__file__).resolve().parents[4] / "scripts/icml2027-cycle-three-context.py")
)["Suffix"]


@torch.inference_mode()
def test_prefill_and_interventions():
    torch.manual_seed(142)
    model = Model(preset("F2", "tiny")).eval()
    x = torch.randint(90, (1, 448))
    x[:, -32:] = x[:, 32:64]
    prefix = x[:, :-256]
    state = model.commit(prefix)
    score = score_suffix(model, x, head_off=True)
    reader = Suffix(model, prefix, state, {})
    with pytest.raises(ValueError, match="changed prefill"):
        reader.commit(prefix.roll(1))
    assert score_suffix(reader, x, head_off=True) == score
    plain = Model(preset("F2", "tiny", alignment=False)).eval()
    plain.load_state_dict({k: model.state_dict()[k] for k in plain.state_dict()})
    fixed = Model(preset("FF", "tiny")).eval()
    fixed.load_state_dict(model.state_dict())
    for key, control in (("no_feedback", fixed), ("no_alignment", plain)):
        ablated = Suffix(model, prefix, state, {key: True})
        assert score_suffix(ablated, x) == score_suffix(control, x)
    assert score_suffix(reader, x, head_off=True) == score
