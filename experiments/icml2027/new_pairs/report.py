"""Two predeclared conditional families on the same reciprocal pairs."""

from confirmation_training.binding import bind
from crossed_history.report import _table
from interrupted import report as old
from passage_read import report as passage
from vote_state import stats

STATE = ("state", "base", "pooled", "disabled", "removed", "exchange", "recent", "native")
COPY = ("base", "recent", "removed_base", "exchange_base")


def _robust(parts, names):
    for split in parts:
        for key in names:
            e = split["effects"][key]
            if not (e["scale"] > 0. and e["band"][0] > 0. and e["trimmed"] > 0.):
                return False
    return True


def copy_decision(parts):
    return dict(copy_distance=_robust(parts, COPY[1:]))


def state_decision(parts):
    added = _robust(parts, ("base", "pooled", "disabled"))
    return dict(increment=added,
                state_distance=added and _robust(parts, ("removed", "exchange", "recent")))


def _family(levels, decide):
    """Preserve the original resampling, error checks and paired trimming."""
    diffs = tuple((k, levels[0]) for k in levels[1:])
    draws = bind(stats._draws, DIFFS=diffs)
    contrasts = bind(passage._contrasts, DIFFS=diffs, _draws=draws, decisions=lambda _: {})
    summarize = bind(old._summarize, LEVELS=levels, DIFFS=diffs, _contrasts=contrasts)
    part = bind(old._verify_part, LEVELS=levels, DIFFS=diffs)
    validate = bind(old.validate, _verify_part=part, decisions=decide)
    reduce = bind(old.summarize, LEVELS=levels, _summarize=summarize, decisions=decide,
                  validate=validate)
    return reduce, validate


copy_summary, copy_check = _family(COPY, copy_decision)
state_summary, state_check = _family(STATE, state_decision)


def _family_tables(out, title, data, levels):
    out.extend(["## " + title, ""])
    for k, v in data["decisions"].items():
        out.extend(["* " + k.replace("_", " ").capitalize() + (" passed." if v else " failed.")])
    out.append("")
    _table(out, ("Forecast", "Overall NLL", "Split 0", "Split 1"),
           [(k, *(f'{s["levels"][k]["mean"]:.7f}' for s in [data, *data["splits"]]))
            for k in levels])
    _table(out, ("Reference", "Gain", "Positive / tied / negative", "No donor overlap"),
           [(k, f'{v["mean"]:+.7f}', f'{v["better"]} / {v["ties"]} / {v["worse"]}',
             "—" if v["unflagged"] is None else f'{v["unflagged"]:+.7f}')
            for k in levels[1:] for v in [data["effects"][k]]])
    for j, part in enumerate(data["splits"]):
        out.extend([f'### Split {j}', ""])
        _table(out, ("Reference", "Gain", "Joint limits", "Trimmed", "Positive / tied / negative"),
               [(k, f'{v["mean"]:+.7f}', f'[{v["band"][0]:+.7f}, {v["band"][1]:+.7f}]',
                 f'{v["trimmed"]:+.7f}', f'{v["better"]} / {v["ties"]} / {v["worse"]}')
                for k in levels[1:] for v in [part["effects"][k]]])


def render(result):
    from . import validate
    validate(result)
    costs = result["work"]
    out = [
        "# Predicting beyond continued bigrams", "",
        "These are two exploratory families on the same constructed interruptions. "
        "The neural window is 4,096 tokens in both. A positive gain is the reference "
        "minus the first forecast's loss, in nats per supplied target. The 120 reciprocal "
        "pairs provide descriptive means. Within each split, joint limits use the 97.5th "
        "percentile of the maximum standardized absolute bootstrap deviation for that "
        "family. Splits condition on fixed, shared material. Trimming removes up to "
        "three largest positive pairs. No donor overlap excludes pairs with a "
        "32-token suffix match to a distractor.", "",
        "Base pools all earlier successors of the longest matching key among lengths "
        "16, 8 and 4. State adds a posterior over page-exclusive types. Pooled shares "
        "the type support but pools the page distributions before updating. Disabled "
        "replaces one type expert with base, while removed and exchange rebuild the "
        "entire bank. Recent uses calibrated recent memory. Native is the frozen forecast. "
        "See the [design](DESIGN.md) for decisions.", ""]
    _family_tables(out, "Exact successor pooling", result["copy"], COPY)
    _family_tables(out, "Additional vocabulary state", result["state"], STATE)
    out.extend(["## Work and observed bigrams", ""])
    _table(out, ("Quantity", "Primary bank"),
           [("Typed index bytes, peak", f'{costs["peak_bytes"]:,}'),
            ("Typed index bytes, mean", f'{costs["total_bytes"]/240:,.1f}'),
            ("Four-token matches per query, mean", f'{costs["scanned"]/61440:.3f}'),
            ("Four-token matches per query, maximum", f'{costs["peak"]:,}'),
            ("Eligible observations", f'{costs["eligible"]:,}'),
            ("Repeated bigrams", f'{costs["repeated"]:,}'),
            ("Strict gains on repeated bigrams over base", str(costs["strict_repeat"])),
            ("Repeated contribution, nats per target", f'{costs["on_repeat"]:+.8f}'),
            ("Other contribution, nats per target", f'{costs["elsewhere"]:+.8f}')])
    out.extend(["Both contributions use all 61,440 targets as the denominator. "
                "Gains smaller than or equal to 10⁻¹² count as ties. The index byte count "
                "excludes state, runtime, construction and verification buffers. "
                "This measurement does not estimate decoding latency.", ""])
    return "\n".join(out)
