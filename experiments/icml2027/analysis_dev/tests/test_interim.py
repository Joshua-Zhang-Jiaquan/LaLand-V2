"""Read only complete timing prefixes on an active worker."""

import json
import pytest
from analysis_dev.interim import timed_events


def test_prefix_cutoff_and_restore(tmp_path):
    path = tmp_path / "events"
    entries = [
        {"step": 1, "event": "restored"},
        {"step": 2, "event": "restored"},
        {"step": 128, "event": "update"},
    ]
    path.write_text("".join(json.dumps(t) + "\n" for t in entries) + '{"step":129')
    assert timed_events(path) == entries
    path.write_text("".join(json.dumps(t) + "\n" for t in entries[1:]))
    with pytest.raises(ValueError, match="replay missing"):
        timed_events(path)
    path.write_text(json.dumps(entries[0]))
    with pytest.raises(ValueError, match="no timed endpoint"):
        timed_events(path)
