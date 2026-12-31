"""Gate and geometry for a within-checkpoint comparison on familiar development rows."""

from pathlib import Path

from donor_65.members import require, sha

HERE = Path(__file__).resolve().parent
DESIGN = "d407908be00d520dcf89fb03146936cf889d359efbcd7e07c75a6dbcd2a8bbf0"
LONG = 524288
SHORT = 262144
GUARD = 4096
SCORED = 256
CUT = LONG - SHORT - GUARD
OFFSET = (LONG - SHORT) // 16
STEPS = (128, 8834, 10882, 11394, 11650, 11778)
STAGES = {11650: SHORT, 11778: LONG}
SAMPLES = 40


def geometry():
    require(
        sha(HERE / "DESIGN.md") == DESIGN
        and CUT == 258048
        and CUT % 4096 == (LONG - SHORT) % 4096 == 0
        and LONG - SCORED - CUT > 262144
        and GUARD >= 256
        and SHORT - SCORED == 261888
        and OFFSET == 16384,
        "changed remote comparison",
    )
    return dict(
        full=LONG,
        crop=SHORT,
        recent_guard=GUARD,
        exchanged=CUT,
        targets=SCORED,
        minimum_index_distance=LONG - SCORED - CUT + 1,
        intervening=LONG - SCORED - CUT,
        page_offset=OFFSET,
    )
