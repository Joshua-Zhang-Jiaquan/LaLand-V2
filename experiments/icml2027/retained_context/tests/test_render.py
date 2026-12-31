import csv
from io import StringIO
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from retained_context import render


def test_published_values_and_table():
    output = StringIO()
    data = render.checked()
    render.values(data, output)
    here = Path(render.__file__).resolve().parent
    assert output.getvalue() == (here / "gain.csv").read_text()
    assert len(list(csv.DictReader(StringIO(output.getvalue())))) == 16
    table = (here / "README.md").read_text()
    for arm in render.ORDER:
        row = next(
            line for line in table.splitlines() if line.startswith("| " + arm + " |")
        )
        numbers = re.findall(r"[+−]?\d+\.\d{5}", row)
        actual = [float(v.replace("−", "-")) for v in numbers]
        x = data[arm]
        expected = [
            x[k]["mean"]
            for k in (
                "progress_short",
                "progress_long",
                "initial_context",
                "final_context",
                "change",
            )
        ] + x["change"]["ci95"]
        assert actual == [round(v, 5) for v in expected]
    svg = ET.fromstring((here / "gain.svg").read_text())
    assert svg.tag.endswith("svg")
    assert all(not e.tag.endswith("script") for e in svg.iter())
