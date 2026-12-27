from pathlib import Path

import compare3815 as report
import pytest


def test_endpoint_splicing(monkeypatch):
    def rows(start, end, mult):
        return [
            dict(
                step=i,
                restored=start if i == start + 1 else None,
                wall_seconds=mult,
                total=i * 524288,
                sources={"en_cc": 524288},
                active_targets=511111,
                lr_L=0.0005,
                padding=0,
                validation=dict.fromkeys(("english", "chinese", "math", "qa"), 3.0)
                if i == end
                else {},
            )
            for i in range(start + 1, end + 1)
        ]

    def scores(path, modes):
        meta = dict(step=3815, data="A", foundation="F", model="M")
        return meta, {("doc",): [1.0] * len(modes)}

    bad_pin = False

    def read(path):
        if path.parent.name in ("step-00002250", "step-00003750"):
            return dict(
                step=int(path.parent.name[5:]),
                digest="Z",
                imported_from=dict(digest="X" if bad_pin else "Z"),
                files={"L.pt": "same"},
                run=read(path.parent.parent / "run.json"),
            )
        if path.name == "complete.json":
            return dict(run=read(path.parent.parent / "run.json"), digest="M", validation=3.0)
        return dict(
            target="worker",
            variant=path.parent.name,
            history=path.parent.name == "iterative",
            seed=42,
            horizon=3815,
            branch=954,
            data="A",
            foundation="F",
            layout=1,
            config=1,
            precision="bf16-fp32-scan",
            tokenizer=1,
            source=1,
            world=8,
        )

    monkeypatch.setattr(report, "load_parts", scores)
    monkeypatch.setattr(report, "read", read)
    monkeypatch.setattr(report, "pilot_prefix", lambda *a: (rows(954, 2000, 4), rows(954, 2000, 3)))
    monkeypatch.setattr(
        report,
        "summarize",
        lambda *a: dict(macro=dict(full=3.0, low=3.0, low_minus_full=dict(ci95=[-0.01, 0.01]))),
    )
    monkeypatch.setattr(
        report, "read_interval", lambda p, a, b: rows(a, b, 3 if p.name == "low" else 4)
    )
    answer = report.final_report(*[Path("test")] * 5)
    assert answer["costs"]["hl"][-1]["gpu_hours"] == pytest.approx(2861 * 4 * 8 / 3600)
    assert answer["costs"]["low"][-1]["gpu_hours"] == pytest.approx(2861 * 3 * 8 / 3600)
    assert not answer["positive_development_lower_bound"]
    bad_pin = True
    with pytest.raises(ValueError, match="restart"):
        report.final_report(*[Path("test")] * 5)
    bad_pin = False
    monkeypatch.setattr(report, "read_interval", lambda p, a, b: rows(a + 1, b, 4))
    with pytest.raises(ValueError):
        report.final_report(*[Path("test")] * 5)
