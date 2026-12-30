"""Validate the public S17 direct measurements against the recorded private digests."""

from . import direct, report

COMPLETE = "c9aec0e22d283899f59eb2f0b05b840e7abbd5a3c33d4d4567c17ab19b8f2ae1"
REVIEWED = "5c39df784de3ec9f7058192338dadd08ee0ae2962a01eb8c59f842f5e8142ad3"
PUBLISHED = "5d8f9713d3bad3cc319067a1029b84377fdf1847895f9143e655e3aea86921d1"
PASSED = True


def check(side):
    report.need(
        side["receipt"] == COMPLETE
        and side["reviewed_sha256"] == REVIEWED
        and report.sha(report.encode(side)) == PUBLISHED,
        "unrecognized direct evidence",
    )
    report.need(direct.verify(side) is PASSED, "execution decision changed")
    parent = report.load(report.G)["results"]["totals"]
    counts = side["execution"]["overall"]
    extra = sum(row["answer_tokens"] for row in parent.values()) - counts["queries"]
    # One earlier gold ID is added for each subsequent target at scoring.
    report.need(extra == 2207, "changed teacher-forced comparison")
    return dict(
        passed=PASSED,
        queries=counts["queries"],
        mismatched_queries=counts["mismatched_queries"],
        reveal_rounds=counts["reveal_rounds"],
        extra_scoring_calls=extra,
    )


def load():
    side = report.read(report.SCREENS / "joint-direct.json", PUBLISHED)
    check(side)
    return side


if __name__ == "__main__":
    print(check(load()))
