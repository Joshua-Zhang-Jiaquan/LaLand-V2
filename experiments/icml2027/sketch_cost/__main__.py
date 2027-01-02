"""Rebuild the trained 16K cost report from two public summaries. Standard library only."""
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from sketch_timing import render as registered_table
from sketch_speed_tables import render as optimized_table

HERE = Path(__file__).resolve().parent
BASE = "69cdd55094801ea0cc6ad4790817e3314b29a539e3a7130a4b1ae4c3a5e17cbc"
SECOND = "39487c61ac3a8243e96bdc83f7eaa8cd4d1d613d3017f977071871167887df1d"
RECEIPT = "c9a4e131de509e3bcae856b7ae5c34babc75692fead7a90f290f5dcc05726b60"
LABELS = ("Prompt projection", "Features", "Feedback", "Other reader work")
COLORS = ("#3266a6", "#0b8474", "#bd5e24", "#acbbcb")


def load(path, expected):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != expected:
        raise ValueError("timing aggregate digest mismatch")
    return json.loads(blob)


def cells(b):
    for mode in ("S", "R"):
        for version in ("original", "both"):
            clock = b["policies"][mode]["timings"][version]["times"]["cpu"]
            ns = clock["phase_ns"]
            projection = ns["prompt_projection"]
            features = ns["first_features"] + ns["second_features"]
            feedback = ns["feedback"]
            other = sum(ns.values()) - (projection + features + feedback)
            units = (projection, features, feedback, other)
            if min(units) < 0 or sum(units) != clock["total_ns"]:
                raise ValueError("inconsistent CPU totals")
            yield mode, version, tuple(t / 16_000_000 for t in units)


def figure(b):
    # Use a common zero and scale for all four implementation/policy combinations.
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1120", height="624",
                      viewBox="0 0 1120 624", role="img")
    ET.SubElement(root, "title").text = "Two changes reduce CPU cost for both 16K readers"
    ET.SubElement(root, "desc").text = (
        "In milliseconds per prompt and 256 predictions, S fell from 415.84 to 208.15. "
        "R fell from 621.31 to 346.87. The neural forward pass is excluded."
    )

    def label(x, y, text, size=17, bold=False, color="#172e43", align="start"):
        node = ET.SubElement(root, "text", x=str(x), y=str(y), fill=color)
        node.set("font-family", "DejaVu Sans, sans-serif")
        node.set("font-size", str(size))
        node.set("font-weight", "bold" if bold else "normal")
        node.set("text-anchor", align)
        node.text = text

    def box(x, y, w, h, fill):
        ET.SubElement(root, "rect", x=f"{x:.4f}", y=str(y), width=f"{w:.4f}",
                      height=str(h), fill=fill)

    box(0, 0, 1120, 624, "#ffffff")
    label(36, 43, "LaLand-V2    /    F2    /    16K DEVELOPMENT", 15, True, "#0b7069")
    label(36, 87, "Two changes reduce CPU cost for both readers", 32, True)
    label(36, 121, "Process CPU time in ms per 16,128-token prompt and 256 accepted predictions", 19)
    for x, text, color in zip((36, 298, 497, 693), LABELS, COLORS, strict=True):
        box(x, 155, 19, 17, color)
        label(x + 29, 170, text, 17)

    scale = 1.13
    for n in range(0, 701, 100):
        x = 222 + scale * n
        box(x, 219, 1, 272, "#dae3ec")
        label(x, 210, str(n), 15, color="#476178", align="middle")
    for i, (mode, version, row) in enumerate(cells(b)):
        y = (230, 291, 371, 432)[i]
        version_name = "Original" if version == "original" else "Optimized"
        label(36, y + 28, mode + "   " + version_name, 18, True)
        x = 222
        for color, t in zip(COLORS, row, strict=True):
            if t:
                box(x, y, scale * t, 42, color)
                x += scale * t
        label(x + 11, y + 28, f"{sum(row):.2f}", 18, True)
    box(36, 512, 1048, 1, "#acbbcb")
    label(36, 544, "S searches once. R uses the first result to revise its second search.", 18, True)
    label(36, 576, "Optimized runs combine guarded prompt projection with native feature packing.", 17)
    label(36, 602, "16 documents per bar, one CPU thread. Neural inference and verification are excluded.", 17)
    return ET.tostring(root, encoding="unicode") + "\n"


def reports():
    a = load(HERE / "registered.json", BASE)
    b = load(HERE / "optimized.json", SECOND)
    if (a["generated"] or a["requests"] != 64 or b["requests"] != 128
            or a["documents"] != b["documents"] or a["documents"] != 16
            or b["primary_sha256"] != RECEIPT):
        raise ValueError("unexpected timing study")
    return {"REGISTERED.md": registered_table(a),
            "OPTIMIZED.md": optimized_table(b), "phases.svg": figure(b)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="create missing tables and chart")
    opt = ap.parse_args()
    for filename, contents in reports().items():
        target = HERE / filename
        if opt.write and not target.exists():
            with target.open("xb") as stream:
                stream.write(contents.encode("utf8"))
        if target.read_bytes() != contents.encode("utf8"):
            raise ValueError(f"{filename} differs from reproduced output")
        print(filename, sha256(target.read_bytes()).hexdigest())
