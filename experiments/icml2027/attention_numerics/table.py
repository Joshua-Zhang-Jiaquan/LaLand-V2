"""Recover paired disagreement counts and first divergent projection summaries."""

from argparse import ArgumentParser

from . import HERE, PATHS, PROBES, check, read, validate


def row(*items):
    return "| " + " | ".join(str(v) for v in items) + " |"


def render(data):
    measured = validate(data)
    yield "# Keeping the native attention dimensions during incremental decoding"
    yield ""
    yield "Each row compares 64 decisions with the original full decoder at 131K. " \
          "Keys fixes the 80 key and value columns. Queries fixes the 32 local query rows."
    yield ""
    yield row("Input", "Fixed axes", "Body rows differing", "Logit vectors differing",
              "Greedy changes", "Step records differing", "Max logit change", "Max posterior TV")
    yield row("---", "---", "---:", "---:", "---:", "---:", "---:", "---:")
    for name in PROBES:
        for mode in PATHS:
            entry = measured[name][mode]
            s = entry["scores"]
            count = 64 - entry["first"].get("equal", 0)
            check((entry["intact"] == entry["candidate"]) == (count == 0), "inconsistent body trace")
            yield row(name, "none" if mode == "incremental" else mode, count, s["different_logits"],
                      s["greedy_changes"], s["changed_decisions"], f"{s['max_logit']:.6g}",
                      f"{s['max_posterior_tv']:.7g}")
    yield ""
    yield "## First difference for each step"
    yield ""
    yield "Layer indices start at zero. Each entry counts the steps for which the first mismatch " \
          "is the input to that layer's output projection. A dash means all recorded rows matched."
    yield ""
    yield row("Input", "Fixed axes", "Layer index (number of steps)")
    yield row("---", "---", "---")
    for name in PROBES:
        for mode in PATHS:
            d = measured[name][mode]["first"]
            check(all(k == "equal" or k.endswith(".out.input") for k in d), "unreported operation")
            changes = sorted((int(k.split(".")[1]), v) for k, v in d.items() if k != "equal")
            text = ", ".join(f"{i} ({n})" for i, n in changes)
            yield row(name, "none" if mode == "incremental" else mode, text or "—")
    yield ""
    yield "TV denotes total variation. The [archive](trained-11394.json) includes the pointer, " \
          "loss and probability checks. The inputs are generated. See the [limits](DESIGN.md)."


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--sha256", required=True)
    print("\n".join(render(read(HERE / "trained-11394.json", p.parse_args().sha256))))
