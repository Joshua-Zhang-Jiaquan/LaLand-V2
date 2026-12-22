"""Non-training regressions for data quality, recovery and launch controls."""

import json
import sqlite3
from types import SimpleNamespace

import pytest
import torch

from laland.config import recipe
from laland.curation import load_exclusions, problem_stem
from laland.data import REVISION, encode, inputs, records, spans, stage
from laland.dependencies import dependency_offsets
from laland.packing import anchor
from laland.prepare import Progress, requirements
from laland.release import validate_packing, validate_probe
from laland.schedule import allocate
from laland.telemetry import Metrics


@pytest.mark.parametrize(
    "prompt,head,solution",
    [
        ("What is the least common multiple of two and three?", "Question: ", "Solution: "),
        ("求满足条件的最小正整数。", "题目：", "解答："),
        ("Compute the determinant of A.", "## Problem: ", "**Answer:** "),
    ],
)
def test_stem_across_levels_and_embedded_exclusions(prompt, head, solution):
    rows = [
        (f"math_l{level}_megamath", str(level), dict(text=head + prompt + "\n" + solution + answer))
        for level, answer in ((4, "First derivation"), (5, "Alternative answer"))
    ]
    assert problem_stem(rows[0][2]["text"]) == problem_stem(prompt)
    for exclude, expected in [([], 1), ([prompt], 0)]:
        db = sqlite3.connect(":memory:")
        stage(db, rows, 17, exclude, False)
        assert db.execute("select count(*) from raw").fetchone()[0] == expected
    db = sqlite3.connect(":memory:")
    stage(
        db,
        [("en_cc", "web", {"text": "Lecture notes. " + prompt + " See discussion below."})],
        17,
        [prompt],
        False,
    )
    assert not db.execute("select 1 from raw").fetchone()


def test_jsonl_exclusions(tmp_path):
    path = tmp_path / "bench.jsonl"
    path.write_text(
        json.dumps({"question": "One line\nNext LINE", "answer": "do not include"}) + "\n"
    )
    assert load_exclusions(path) == ["one line next line"]
    path.write_text('{"answer":"oops"}')
    with pytest.raises(ValueError, match="prompt"):
        load_exclusions(path)


class CharacterTokenizer:
    """Deterministic test codec with character-aligned offsets."""

    def encode(self, text, **kwargs):
        return SimpleNamespace(
            ids=[ord(c) + 16 for c in text], offsets=[(i, i + 1) for i in range(len(text))]
        )

    def decode(self, ids):
        return "".join(chr(x - 16) for x in ids)


def test_delay_requires_two_operands_and_the_actual_answer():
    tok = CharacterTokenizer()
    src = "qa_nemotron_specialized"

    def pair(question, answer):
        ids, mask = encode(tok, list(spans(src, dict(question=question, answer=answer))))
        doc = dict(src=src, ids=ids, mask=mask, ref="one", family="0" * 64)
        return anchor(doc, "math", tok=tok)

    assert (
        pair("The old museum displayed 500 unrelated books in its gallery.\nWhat is 2 plus 2?", "4")
        is None
    )
    assert pair("Let x=12 and y=7. Find x+y?", "18") is None
    assert pair("Let x=0 and y=9. Find x*y?", "0") is None
    prefix, tail = pair("Let x=12 and y=7. Find x+y?", r"\boxed{19}")
    pos, evidence = next(iter(tail.answers.items()))
    assert tail.mask[pos] and [tok.decode([prefix.ids[p]]) for p in evidence] == ["1", "7"]
    assert dependency_offsets(
        "There are 7 red balls and 6 blue balls.", "How many balls in total?", "13"
    )
    assert not dependency_offsets("Using 5 rows and 8 labels.", "How many balls in total?", "13")


def test_resume_with_durable_source_cursor(tmp_path):
    src = "en_cc"
    root = tmp_path / "input"
    root.mkdir()
    (root / (src + ".jsonl")).write_text(
        "".join(json.dumps(dict(text=f"Test row {i}")) + "\n" for i in range(40))
    )
    path = tmp_path / "db.sqlite"
    db = sqlite3.connect(path)
    identity = {"revision": REVISION}
    targets = {src: {"all": 100}}

    def start(db):
        return Progress(db, identity, targets, byte_budget=50, min_heldout=0)

    def collect(db, progress):
        stage(db, inputs(root, REVISION, None, 0, progress=progress), 0, [], False, progress)

    progress = start(db)
    collect(db, progress)
    assert progress.full(src)
    cursor = progress.cursor[src]
    db.close()
    db = sqlite3.connect(path)
    progress = start(db)
    assert progress.cursor[src] == cursor
    progress.tokenizer = CharacterTokenizer()
    collect(db, progress)
    progress.require_full()
    refs = [ref for _, ref, _ in records(db, src, "train")]
    assert len(set(refs)) == len(refs)
    assert len(refs) > int(cursor.rsplit(":", 1)[1]) + 1
    with pytest.raises(ValueError, match="changed"):
        Progress(db, {"revision": "other"}, targets)


def test_stage_targets_and_proof():
    t = recipe()["training"]
    targets = requirements(t, 0.10)
    src = "qa_llama_nemotron_text"
    assert targets[src]["4096"] >= 1.1 * t["schedule"][0]["quota_tokens"][src]
    assert targets[src]["all"] >= 1.1 * t["data"]["quota_tokens"][src]
    assert targets["qa_megascience_longcot"].get("4096", 0) == 0
    identity = dict(manifest="id", cap=65536)
    linked = sum(r["linked_streams"] * r["context"] for r in allocate(recipe(), 65536))
    data = dict(
        identity=identity,
        complete=True,
        inputs={s["id"]: s["quota_tokens"] for s in t["schedule"]},
        linked={"span": linked},
    )
    validate_packing(data, identity)
    with pytest.raises(ValueError, match="match"):
        validate_packing(data, dict(identity, cap=1048576))
    data["inputs"]["A"]["en_cc"] -= 1
    with pytest.raises(ValueError, match="stage totals"):
        validate_packing(data, identity)


def test_probe_needs_cuda_restart_and_replay():
    rows = [
        dict(
            run_id="r",
            world=2,
            size="1b",
            variant="full",
            manifest="id",
            step=i,
            resumed_from=1 if i == 2 else None,
            device="cuda",
            bf16=True,
            segment=16384,
            grad_norm=1.0,
            loss={"ar": 1.0},
            seconds=1.0,
            positions_per_second=1.0,
            cholesky_failures=0,
            context=65536 if i == 4 else 4096,
            linked_streams=int(i == 4),
            peak_bytes=123,
            replayed_pages=1,
            replay_positions=128,
            counts={"router": 1},
        )
        for i in range(1, 5)
    ]

    def check():
        validate_probe(rows, "id", 2, "1b", "full")

    check()
    for i, key, value in [
        (0, "device", "cpu"),
        (1, "resumed_from", None),
        (3, "replayed_pages", 0),
        (2, "grad_norm", float("nan")),
    ]:
        old = rows[i][key]
        rows[i][key] = value
        with pytest.raises(ValueError):
            check()
        rows[i][key] = old


def test_diagnostic_ranges_and_numerical_failure(tmp_path):
    from laland.memory import geometry

    m = Metrics(torch.device("cpu"), tmp_path, 3, 0)
    with m.collecting():
        geometry(torch.eye(3)[None])
        m.observe("log_decay", torch.tensor([-2.0, -0.25]))
    result = m.finish()
    assert result["dictionary_effective_rank"] == [3.0, 3.0]
    assert result["log_decay"] == [-2.0, -0.25]
    with pytest.raises(torch.linalg.LinAlgError), m.collecting():
        geometry(torch.full((1, 3, 3), float("nan")))
    assert json.loads((tmp_path / "failure-00003-0.json").read_text())["cholesky_failures"] == 1


def test_prepare_with_frozen_codec(tmp_path, monkeypatch):
    """Small end-to-end preparation with a supplied static vocabulary, no fitting."""
    from tokenizers import Tokenizer, models

    from laland import prepare as prep
    from laland.data import MIX, Corpus

    local = tmp_path / "local"
    local.mkdir()
    vocabulary = {f"reserved-{i}": i for i in range(16)}
    for src in MIX:
        rows = []
        for i in range(80):
            a, b = f"{src} {i} prompt", f"{src} {i} response"
            vocabulary[a] = len(vocabulary)
            vocabulary[b] = len(vocabulary)
            rows.append(
                json.dumps({"question": a, "answer": b} if src.startswith("qa_") else {"text": a})
            )
        (local / f"{src}.jsonl").write_text("\n".join(rows) + "\n")
    excluded = tmp_path / "stems.txt"
    excluded.write_text("en_cc 1 prompt\n")
    tok = Tokenizer(models.WordLevel(vocabulary))

    def progress(db, identity, targets):
        return Progress(db, identity, {s: {"all": 28} for s in MIX}, byte_budget=100, min_heldout=0)

    monkeypatch.setattr(prep, "Progress", progress)
    monkeypatch.setattr(prep, "check_inspection", lambda s: None)
    monkeypatch.setattr(prep, "train_tokenizer", lambda *args: (tok, {s: 1 for s in MIX}))
    out = tmp_path / "published"
    prep.prepare(local, out, excluded)
    corpus = Corpus(out, verify=True)
    assert corpus.manifest["stats"]["en_cc.excluded"] == 1
    for src in MIX:
        assert corpus.manifest["profile"][f"{src}.train"]["tokens"] >= 28
        assert corpus.get(src, "train", 0)["ref"].startswith(src + "/")
    with pytest.raises(FileExistsError):
        prep.prepare(local, out, excluded)
