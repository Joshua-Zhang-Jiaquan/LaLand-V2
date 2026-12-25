from laland.hl_data import DOMAINS
from laland.hl_release import validate_rows

gib = 2**30
run = dict(variant="low", branch=0, origin=0, velocity=False, config=dict(size="pilot"), world=8)
rows = [
    dict(
        attempt="trial",
        step=i,
        restored=None if i == 1 else 1,
        seconds=1,
        tokens_per_second=10,
        positions=10,
        active_targets=9,
        ce=1.0,
        peak_reserved=71 * gib,
        grad=dict(L=1, H=0, interface=0),
        gate=0.1,
        teacher_positions=0,
        aux=0,
        validation=dict.fromkeys(DOMAINS, 1.2),
    )
    for i in [1, 2]
]
for peak in (None, 70, 72.9, 73, 73.01):
    trial = [dict(r, peak_board_estimate=peak * gib) if peak else r for r in rows]
    try:
        validate_rows(trial, run, 2)
    except ValueError:
        assert peak in (None, 70, 73.01)
    else:
        assert peak in (72.9, 73)
print("Pilot memory boundary tests passed")
