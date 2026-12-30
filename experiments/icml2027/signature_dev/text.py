"""Check the lookup against both the paired generation and text evidence."""

from shared_results import text_release as paired
from . import public


SOURCE = "8b6ce658396fa2cc32b74f8709cb7a1b306d058e18f6ec51fdf8b8e841ce6212"
TEXT = "63e1ea9dd9edd7d869d58c792439a2e400cbb1eea16cb98bb8381b55f4f66abe"
LIMIT = 0.001


def review_text(row):
    parent = public.provenance(row, "text", SOURCE)
    data, _, _ = paired.load()
    public.need(
        row["source"]["paired_sha256"] == paired.PAIR and parent == data["results"],
        "different text reference",
    )
    raw = row["results"]
    public.need(
        set(raw) == {"coverage", "effects"}
        and set(raw["coverage"]) == set(paired.lengths)
        and set(raw["effects"]) == set(public.RULES),
        "missing rule or length",
    )
    baseline = paired.verify(data)
    values = {}
    for rule in public.RULES:
        rec = raw["effects"][rule]
        values[rule] = paired.bounds(rec, baseline)
        for n in paired.lengths:
            profile = public.coverage(raw["coverage"][n], 2048)
            doc = rec["lengths"][n]
            count = profile[rule]["accepted"]
            public.need(
                count == doc["active_blocks"]
                and 4 * count == doc["correct_top"] + doc["wrong_top"] == doc["touched"],
                "missing active positions",
            )
            if not count:
                for subset in ("overall", *paired.DOMAINS):
                    interval = doc["effects"]["minus_protected"]
                    window = (
                        interval["overall"] if subset == "overall" else interval["domains"][subset]
                    )
                    for key in ("lower", "upper"):
                        public.need(
                            window[key]["mean"] == 0 and window[key]["interval95"] == [0.0, 0.0],
                            "inactive rule changed predictions",
                        )
    return values


def qualifies(generation, effects):
    """Apply the fixed upper identification limit without replacing it with a bootstrap endpoint."""
    return generation and all(
        effects["lookup"][n]["minus_protected"][1] <= LIMIT for n in paired.lengths
    )


def load():
    return public.read(public.HERE / "text.json", TEXT)


def decision():
    status = public.generation(public.load())
    return qualifies(status, review_text(load()))


if __name__ == "__main__":
    print("combined development rule met", decision())
