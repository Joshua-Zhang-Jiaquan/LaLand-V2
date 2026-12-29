"""Only generated arrays and temporary manifests. No mounted packets are used."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from bridge_probe import training


def generated(task, seed, screen=False):
    rng = np.random.default_rng(seed)
    ids = rng.integers(4096, 16384, size=16384, dtype="<u4")
    answers = []
    labels = []
    shift = 9 if screen else 0
    for j in range(16):
        left = 256 + j * 128
        right = 4352 + j * 128
        cut = 14432 + j * 128
        key = np.arange(8) + j * 32
        alias = key + 8
        value = key[:4] + 16
        ids[left : left + 8] = ids[cut - 8 : cut] = key
        ids[left + 8 : left + 16] = alias
        ids[right : right + 8] = alias if task == "related" else key
        if task == "span":
            ids[left + 8 : left + 12] = value
            ids[right : right + 8] = 2000
        else:
            ids[right + 8 : right + 12] = value
        ids[cut : cut + 4] = value
        answers.append([cut, cut + 4])
        labels.append(
            dict(
                answer=[cut + shift, cut + 4 + shift],
                evidence=[left] if task == "span" else [left, right],
            )
        )
    return ids, dict(task=task, answers=answers, annotations=labels)


def packets(parent, monkeypatch):
    root = parent / "training"

    def save(path, blob):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        return hashlib.sha256(blob).hexdigest()

    tags = []
    packets = []
    for i, (part, cohort, _) in enumerate(training._RELEASES):
        folder = root / part
        rows = [dict(task="plain", answers=[])]
        data = [np.zeros(16384, dtype="<u4")]
        for k, task in enumerate(training._TASKS):
            x, row = generated(task, 200 + i * 5 + k, i == 0)
            if i == 0:
                row["slot"] = k
                tags.append(json.dumps(dict(slot=k, task=task, links=row.pop("annotations"))))
            rows.append(row)
            data.append(x)
        meta = dict(
            count=len(rows),
            width=16384,
            positions=len(rows) * 16384,
            tasks={r["task"]: 1 for r in rows},
            rows=save(folder / "rows.json", json.dumps(rows).encode()),
            tokens=save(folder / "tokens.u32", np.stack(data).tobytes()),
        )
        digest = save(folder / "release.json", json.dumps(meta).encode())
        packets.append((part, cohort, digest))
    tag_sha = save(parent / "hl-next16/raw/links.jsonl", "\n".join(tags).encode())
    # The unmodified policy refuses these generated dummy releases.
    with pytest.raises(ValueError):
        training.replay(root)
    # Inject temporary test pins solely into this Python test process.
    monkeypatch.setattr(training, "_ROWS", 5)
    monkeypatch.setattr(training, "_LINKED", 4)
    monkeypatch.setattr(training, "_RELEASES", tuple(packets))
    monkeypatch.setattr(training, "_LINKS", tag_sha)
    return root


def check_aggregate(node):
    if type(node) is int:
        assert node >= 0
    else:
        assert isinstance(node, dict)
        for key, val in node.items():
            assert all(c.isalpha() or c in "_2" for c in key)
            check_aggregate(val)


def test_only_aggregate_numbers_and_all_three_pinned_cohorts(monkeypatch):
    with tempfile.TemporaryDirectory() as directory:
        root = packets(Path(directory), monkeypatch)
        result = training.replay(root)
        check_aggregate(result)
        assert set(result["training_only"]) == {"screen", "early", "late"}
        for scope, count in (("first_query", 3), ("all_queries", 48)):
            block = result["pooled"][scope]
            for task in training._TASKS:
                record = block[task]
                assert record["queries"] == count
                assert (
                    sum(record[k] for k in ("both_hit", "both_miss", "bridge_only", "lexical_only"))
                    == count
                )
                for m in ("bridge", "lexical"):
                    for role in training._ROLES[task]:
                        assert (
                            sum(
                                record[m + "_" + role + "_" + k]
                                for k in ("first", "second", "missing")
                            )
                            == count
                        )
            assert block["related"]["bridge_only"] == count
            assert (
                block["related"]["bridge_anchor_first"]
                == block["related"]["bridge_reply_second"]
                == count
            )
            assert block["span"]["both_hit"] == count
            assert block["math"]["both_hit"] == count
            assert block["update"]["bridge_all_required_top2"] == count
        for name in ("release.json", "tokens.u32", "rows.json"):
            p = root / "screen" / name
            original = p.read_bytes()
            p.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with pytest.raises(ValueError):
                training.replay(root)
            p.write_bytes(original)
        p = root.parent / "hl-next16/raw/links.jsonl"
        p.write_text("{}")
        with pytest.raises(ValueError):
            training.replay(root)


def test_untrusted_inputs_fail_closed(monkeypatch, capsys):
    with tempfile.TemporaryDirectory() as directory:
        root = packets(Path(directory), monkeypatch)
        for disallowed in ("dev", "locked", "evaluation", "test", "held-out", "confirm"):
            path = root.parent / disallowed
            path.symlink_to(root, target_is_directory=True)
            with pytest.raises(ValueError):
                training.replay(path)
        target = root / "screen/rows.json"
        alt = root / "untrusted"
        target.rename(alt)
        target.symlink_to(alt)
        with pytest.raises(ValueError):
            training.replay(root)
        monkeypatch.setattr("sys.argv", ["training", "--training-root", str(root)])
        with pytest.raises(SystemExit) as exc:
            training.main()
        captured = capsys.readouterr()
        assert exc.value.code == 2 and not captured.out and str(root) not in captured.err


def test_label_alignment_and_future_mutation():
    ids, row = generated("related", 323)
    expected = training._score([row], ids[None])
    changed = ids.copy()
    cut = row["answers"][0][0]
    changed[cut:] = 42
    assert expected["first_query"] == training._score([row], changed[None])["first_query"]
    label = row["annotations"][0]
    label["evidence"][1] = cut - 16
    with pytest.raises(ValueError):
        training._score([row], ids[None])
    label["evidence"][1] = 0
    label["answer"][1] += 9
    with pytest.raises(ValueError):
        training._score([row], ids[None])


def test_update_scores_current_and_stale_independently():
    result = training._record("update", (11, 42), (11, 3), (42, 7))
    assert (
        result["lexical_stale_first"] == result["bridge_reply_first"] == result["bridge_only"] == 1
    )
    assert result["bridge_all_required_top2"] == 1 and not result["bridge_all_evidence_top2"]
