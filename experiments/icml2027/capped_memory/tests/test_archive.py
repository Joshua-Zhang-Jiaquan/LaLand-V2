import base64
import numpy as np
import pytest

from capped_memory.run import unpack


def test_archive_requires_positional_binding_and_no_change_outside_redirect():
    x = np.full((2, 2, 2, 3, 2, 256), 4, dtype="<f4")
    flags = np.zeros((40, 2, 8), dtype=np.bool_)
    expected = np.full((40, 2, 2, 2, 256), 4, dtype=np.float64)
    routes = [str(j) for j in range(80)]
    item = dict(
        index=1,
        data=base64.b64encode(x.tobytes()).decode("ascii"),
        checks=[
            dict(
                route=str(j),
                checked=[[dict(calls=1) for _ in range(3)] for _ in range(2)],
            )
            for j in range(4, 8)
        ],
    )
    assert np.array_equal(unpack(1, item, expected, flags, routes), x)
    with pytest.raises(ValueError, match="ordered pages"):
        unpack(1, item, expected, flags, list(reversed(routes)))
    expected[2, 1, 0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="deployment"):
        unpack(1, item, expected, flags, routes)
    expected[2, 1, 0, 0, 0] = 4.0
    x[0, 0, 0, 2, 0, 0] = 1.0
    item["data"] = base64.b64encode(x.tobytes()).decode("ascii")
    with pytest.raises(ValueError, match="equal routes"):
        unpack(1, item, expected, flags, routes)
    flags[2, 0, 0] = True
    assert np.array_equal(unpack(1, item, expected, flags, routes), x)
