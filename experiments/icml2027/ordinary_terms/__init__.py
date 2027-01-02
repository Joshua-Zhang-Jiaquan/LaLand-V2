"""One private ordinary development capture at the terminal F2 boundary."""

from pathlib import Path

from endpoint_correction import fetch, need, validate

HERE = Path(__file__).resolve().parent
BOUNDARY = "e3b64b76268eebe4867c5109e8d5212e091ad61f9071829bb5876db4a9c54623"
ENDPOINT = "a36c4b258ffcc1525bf0d637df8d8bd399e7795835b9610798f4ccbae0fd4e38"
SHARED = "bba7a0d89d3af90c41c69719672f05a6f00aeae62d3b6b4dd2c5de07b63f416e"


def anchors(arm, step, boundary):
    need(
        arm == "F2" and type(step) is int and step == 11778 and boundary == BOUNDARY,
        "only the registered terminal F2 reader is eligible",
    )
    a = validate(fetch(HERE.parent / "endpoint_correction/evidence/F2.json", ENDPOINT))
    b = fetch(HERE.parent / "shared_stages/evidence/f2-11778.json", SHARED)
    second = b["readers"][arm]
    h, s = a["header"], second["header"]
    need(
        b["split"] == s["split"] == "development"
        and b["documents"] == 16
        and b["targets"] == 4096
        and b["panel"] == s["panel"]
        and h["arm"] == s["identity"]["arm"] == arm
        and h["step"] == b["step"] == s["identity"]["step"] == step
        and h["boundary"] == s["boundary"] == boundary
        and h["checkpoint"] == s["identity"]["checkpoint"]
        and h["precision"] == s["precision"] == "cpu-bf16"
        and h["torch"] == s["torch"]
        and s["identity"]["positions"] == 10**10,
        "different public endpoints",
    )
    return a, second
