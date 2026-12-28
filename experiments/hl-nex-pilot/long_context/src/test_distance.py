import torch, pytest, numpy as np
from laland.hl_model import Pair
from laland.hl_config import recipe
from laland import hl_memory
from distance import prompts, run, force_page, CAP, HALF


def test_full_distance_geometry():
    docs = np.random.default_rng(9).integers(0, 248070, (32, 16896), dtype=np.uint32)
    base, added, kv, pages = prompts(docs)
    assert len(base) == len(added) == CAP
    assert sum(CAP - 15 - p * 128 - 12 > HALF for p in pages) == 5
    for x, p in zip(kv, pages, strict=True):
        assert np.array_equal(added[p * 128 : p * 128 + 12], x)
        assert x.tobytes() not in base.tobytes()


def test_forcing_fails_closed():
    original = hl_memory.select_pages
    for invalid in (-1, 0, 5):
        with pytest.raises(ValueError):
            with force_page([invalid]):
                hl_memory.select_pages(torch.ones(1, 1, 4), None, torch.tensor([5]), 4, 4)
        assert hl_memory.select_pages is original


@pytest.mark.parametrize(
    "arm,history", [("low", False), ("slow", False), ("slow", True), ("iterative", True)]
)
def test_stream(arm, history):
    torch.manual_seed(57)
    docs = np.random.default_rng(7).integers(0, 101, (1, 16896), dtype=np.uint32)
    pair = Pair(recipe("tiny"), arm, history).eval()
    r = run(pair, torch.device("cpu"), docs, 4096, True, 32, 512)
    assert r["length"] == 4096 and r["prompt_tokens"] == 4089
    if history:
        assert all(x["hit"] == 1 for x in r["answers"]["correct"])
        assert all(x["hit"] == 0 for x in r["answers"]["wrong"])
        z = run(pair, torch.device("cpu"), docs, 4096, False, 8, 512)
        assert z["cache_pages"] == 8 and z["answers"]["normal"][0]["eligible"] == 0
        assert all(x["eligible"] or not x["hit"] for x in z["answers"]["normal"])
    else:
        assert list(r["answers"]) == ["normal"]


def test_reporting(tmp_path):
    import json
    from aggregate import report

    for rank in range(8):
        row = dict(
            arm="A",
            manifest="step1250",
            capacity=1024,
            lang=("english", "chinese")[rank // 4],
            rep=(rank // 2) % 2,
            inserted=rank % 2,
            length=CAP,
            prompt_tokens=CAP - 7,
            cache_pages=0,
            peak_reserved_gib=2,
            prefix_positions_s=1.5,
            answers=dict(
                normal=[
                    dict(
                        depth=j,
                        gap=CAP - 15 - 128 * int((j + 0.5) / 10 * (CAP // 128 - 2)) - 12,
                        first=rank % 2,
                        exact=rank % 2,
                        first_nll=3 - rank % 2,
                    )
                    for j in range(10)
                ]
            ),
        )
        path = tmp_path / f"A-{rank}-1024.json"
        path.write_text(json.dumps(row))
    out = report(tmp_path, "A")["1024"]["by_language"]["chinese"]["far"]["normal"]
    assert (
        out["exact"] == 10 and out["removed_exact"] == 0 and out["removed_minus_present_nll"] == 1
    )
    row["rep"] = 0
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        report(tmp_path, "A")
