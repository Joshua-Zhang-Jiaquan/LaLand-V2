"""Check published CPU evidence using only the standard library."""

from hashlib import sha256
import json
from pathlib import Path

PINS = {
    "gloo": "3863bce28d1d3e5012b3bf97aced335c17204930f6318192fa39cf42c3b98259",
    "trace": "11dcb7cc02cf393f43dc9c244ec3885848fdcab1f5b1df6a05fdc8484995226d",
    "storage-256": "4fd5809a12e2f6bd2908be964175b570953cc5fb414f8b2fc12672a9715e7778",
    "storage-512": "31b307c0f295dc8a94c16da76ad9e7d904cf7bf195396d600793b48410c10b00",
}


def check(ok):
    if not ok:
        raise ValueError("changed CPU projection evidence")


def review():
    rows = {}
    for name, pin in PINS.items():
        raw = (Path(__file__).with_name("evidence") / (name + ".json")).read_bytes()
        check(sha256(raw).hexdigest() == pin)
        rows[name] = json.loads(raw)
        check(rows[name]["hardware_qualified"] is False)
    check(len({r["torch"] for r in rows.values()}) == 1)
    trace = rows["trace"]
    check(
        trace["expected_eager_pattern"] is True
        and trace["stream_cast"]["active_copies"] == 2
        and trace["projection_grad"]["active_copies"] == 1
    )
    ddp = rows["gloo"]
    check(
        ddp["backend"] == "gloo"
        and ddp["device"] == "cpu"
        and ddp["world_size"] == 2
        and ddp["synthetic"]
        and ddp["answer_tokens_per_rank"] == [16, 0]
    )
    entries = 0
    for x, case in zip(ddp["checks"], ("lexical", "loop", "ar", "control", "latent"), strict=True):
        count = sum(step["forward_entries"] for step in x["matched_updates"])
        check(
            x["case"] == case
            and x["same_state_on_ranks"]
            and x["bitwise_model_and_optimizer"]
            and len(x["matched_updates"]) == 2
            and count == x["padded_gradients"]
            and all(z["casts"] == 8 and z["replay_entries"] > 0 for z in x["matched_updates"])
        )
        entries += count
    saved = []
    for d in (256, 512):
        x = rows[f"storage-{d}"]
        a, b = x["reference"], x["candidate"]
        check(
            x["device"] == "cpu"
            and x["active"] == 248070
            and x["shape"] == [248320, d]
            and a["returned_bytes"] == b["returned_bytes"] == 248320 * d * 4
            and a["gradient_sha256"] == b["gradient_sha256"]
            and all(
                sum(t["positive_self_cpu_bytes"].values()) == t["positive_total_bytes"]
                for t in (a, b)
            )
            and b["positive_total_bytes"] == b["returned_bytes"]
            and a["positive_total_bytes"] - b["positive_total_bytes"]
            == x["difference_bytes"]
            == x["expected_prefix_bytes"]
            == 248070 * d * 4
        )
        saved.append(x["difference_bytes"])
    return dict(gradients=entries, fewer_allocated_cpu_bytes=saved)


if __name__ == "__main__":
    print(json.dumps(review(), sort_keys=True))
