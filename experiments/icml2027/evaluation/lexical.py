"""One development-only route audit for exhaustive, indexed and lexical checkpoints.

This observer records the existing linked reader without changing its selection,
generation, causal scoring, or copy intervention. It is additive to historical releases.
"""

import argparse
from datetime import timedelta
import hashlib
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from data import check, sha
from . import development as dev, linked, score_checkpoint as frozen, route_position as position


VERSION = "icml2027-matched-routes-v1"
BUDGET = {"exhaustive": 40, "indexed": 64, "lexical": 62}
REGION = {
    "exhaustive": "coarse_top4",
    "indexed": "shortlist_induced_top4",
    "lexical": "shortlist_induced_top4",
}
gate = dev.gate
select = dev.select


def observer_id():
    return hashlib.sha256((sha(Path(__file__)) + sha(Path(position.__file__))).encode()).hexdigest()


def source_id():
    # Preserve the original evaluator identity and bind the new observer separately.
    return hashlib.sha256((frozen.source_id() + observer_id()).encode()).hexdigest()


def _method(m):
    name = getattr(m.cfg, "retrieval", None)
    check(
        name in BUDGET and m.cfg.correction != "evicted" and not m.training,
        "require an active complete research archive in evaluation mode",
    )
    if name == "lexical":
        check(
            m.cfg.supervision == "none" and m.cfg.archive == "device",
            "lexical routing must have no supervised route labels",
        )
    check(dev._region_metric(m) == REGION[name], "changed region semantics")
    return name


def _route(method, diag, pages, n):
    """Validate the one live read. Exclude the automatic recent page from every set."""

    def ids(key, width):
        t = diag.get(key)
        check(
            isinstance(t, torch.Tensor)
            and t.shape == (1, 1, width)
            and t.dtype in (torch.long, torch.int32),
            "missing route diagnostics",
        )
        row = t[0, 0].tolist()
        valid = [i for i in row if i >= 0]
        check(min(row) >= -1 and len(valid) == len(set(valid)), "invalid or repeated route IDs")
        return valid

    check(n >= 0 and n % 2 == 0, "non-block prefix")
    candidates = ids("candidates", BUDGET[method])
    shortlist = ids("shortlist", 16)
    selected = ids("selected", 2)
    regions = ids("regions", 4)
    check(
        all(i < n - 1 for i in candidates) and set(shortlist) <= set(candidates),
        "noncausal or invented candidate",
    )
    check(
        len(shortlist) == min(16, len(candidates))
        and selected == shortlist[:2]
        and len(selected) == min(2, max(0, n - 1))
        and pages == diag["selected"][0, 0].tolist()
        and pages == selected + [-1] * (2 - len(selected)),
        "inconsistent live selection",
    )
    if method == "exhaustive":
        check(
            all((r + 1) * 8 <= n for r in regions)
            and set(candidates)
            == {8 * r + i for r in regions + [n // 8] for i in range(8) if 8 * r + i < n - 1},
            "coarse candidate extent",
        )
    else:
        check(
            list(dict.fromkeys(i // 8 for i in shortlist))[:4] == regions,
            "induced regions must follow the shortlist",
        )
    return dict(candidates=candidates, shortlist=shortlist, selected=selected)


class _Observer:
    """Pass through every model call. Store only a validated single-query live route."""

    def __init__(self, model):
        self.model = model
        self.method = _method(model)
        self.reads = []

    def __getattr__(self, key):
        return getattr(self.model, key)

    def prepare(self, *args, **kwargs):
        result = self.model.prepare(*args, **kwargs)
        if kwargs.get("read_only"):
            diag = kwargs["diagnostics"]
            if "force" not in diag:
                check(
                    args[0].shape == (1, 1, 32) and bool(args[0].eq(self.cfg.mask_id).all()),
                    "linked reader must receive an unrevealed block",
                )
                pages = result[2][0, 0].tolist()
                self.reads.append(_route(self.method, diag, pages, args[4][4].size(1)))
        return result

    def predict(self, state, *args, **kwargs):
        result = self.model.predict(state, *args, **kwargs)
        if kwargs.get("diagnostics") is not None:
            self.reads.append(
                _route(
                    self.method,
                    kwargs["diagnostics"],
                    result[2][0].tolist(),
                    0 if state is None else state[4].size(1),
                )
            )
        return result


def _mark(part, method):
    return dict(part, routing_protocol=VERSION, routing=method)


def _check(parts):
    method = parts[0].get("routing")
    check(
        method in BUDGET
        and all(
            p.get("routing") == method
            and p.get("routing_protocol") == VERSION
            and p["region_metric"] == REGION[method]
            for p in parts
        ),
        "inconsistent router shards",
    )
    return method


def evaluate(m, root, rank, world, n, retrieve=True, *, head_off=False):
    observer = _Observer(m)
    part = dev.evaluate(observer, root, rank, world, n, retrieve, head_off=head_off)
    check(len(observer.reads) == 4 * len(part["trials"]), "missing development read")
    for trial, route in zip(part["trials"], observer.reads[::4], strict=True):
        trial["valid_candidates"] = len(route["candidates"])
    return _mark(part, observer.method)


def aggregate(parts):
    method = _check(parts)
    result = dev.aggregate(parts)
    for row in result["trials"]:
        check(
            row["hit"] <= row["shortlist_hit"] <= row["candidate_hit"]
            and 2 <= row["valid_candidates"] <= BUDGET[method],
            "invalid development coverage",
        )
    return _mark(result, method)


def score_document(m, tokens, annotations, task, seed, oracle=False, *, head_off=False):
    observer = _Observer(m)
    rows = linked.score_document(
        observer, tokens, annotations, task, seed, oracle, head_off=head_off
    )
    # No evidence labels enter the observer. Compute coverage only after prediction.
    for row, ann, route in zip(rows, annotations, observer.reads, strict=True):
        pages = linked.required_pages(task, ann["evidence"])
        selected = route["selected"]
        count = lambda ids: sum(p in ids for p in pages)
        check(
            row["selected"] == count(selected) and row["shortlist"] == count(route["shortlist"]),
            "inconsistent observed route",
        )
        first = selected[0] if selected else -1
        row.update(
            candidate=count(route["candidates"]),
            valid_candidates=len(route["candidates"]),
            first_required=int(first in pages),
            first_evidence=int(first == pages[0]),
            reply_first=None if task == "math" else int(first == pages[-1]),
            stale_first=int(first == ann["evidence"][0] // 16) if task == "update" else None,
        )
    return rows


def linked_evaluate(m, root, rank, world, oracle=False, *, head_off=False):
    method = _method(m)
    records = []
    for identity, tokens, annotations in linked.documents(root, rank, world):
        seed = 210000 + linked.LANGUAGES.index(identity["domain"]) * 10000 + identity["id"] * 100
        answers = score_document(
            m, tokens, annotations, identity["task"], seed, oracle, head_off=head_off
        )
        records.append(dict(identity, answers=answers))
    return _mark(
        dict(
            protocol=linked.VERSION,
            split="development",
            panel=linked.PANEL,
            tokenizer=linked.TOKENIZER,
            rank=rank,
            world=world,
            decoder=m.cfg.decoder,
            region_metric=REGION[method],
            oracle=oracle,
            head_off=head_off,
            records=records,
        ),
        method,
    )


def _coverage(rows):
    n = len(rows)
    pages = sum(r["pages"] for r in rows)
    replies = [r for r in rows if r["reply_first"] is not None]
    revisions = [r for r in rows if r["stale_first"] is not None]
    out = dict(
        queries=n,
        required_pages=pages,
        reply_queries=len(replies),
        revision_queries=len(revisions),
        mean_candidates=sum(r["valid_candidates"] for r in rows) / n,
    )
    for k in ("candidate", "shortlist", "selected"):
        complete = [r for r in rows if r[k] == r["pages"]]
        out[k] = dict(
            pages=sum(r[k] for r in rows),
            all_required=len(complete),
            all_rate=len(complete) / n,
            exact_given_all=(
                sum(r["learned"]["exact"] for r in complete) / len(complete) if complete else None
            ),
        )
    for key, eligible in (
        ("first_required", rows),
        ("first_evidence", rows),
        ("reply_first", replies),
        ("stale_first", revisions),
    ):
        count = sum(r[key] for r in eligible)
        out[key] = dict(
            hits=count if eligible else None, rate=count / len(eligible) if eligible else None
        )
    return out


def _summaries(records, method):
    for doc in records:
        task = doc["task"]
        for r in doc["answers"]:
            check(
                all(
                    type(r[k]) is int
                    for k in (
                        "candidate",
                        "valid_candidates",
                        "first_required",
                        "first_evidence",
                        "shortlist",
                        "selected",
                    )
                )
                and 0 <= r["selected"] <= r["shortlist"] <= r["candidate"] <= r["pages"]
                and 2 <= r["valid_candidates"] <= BUDGET[method]
                and 0 <= r["first_evidence"] <= r["first_required"] <= min(1, r["selected"]),
                "invalid route counts",
            )
            check(
                (
                    r["reply_first"] is None
                    if task == "math"
                    else r["reply_first"] in (0, 1) and r["reply_first"] <= r["first_required"]
                )
                and (
                    r["stale_first"] is None
                    if task != "update"
                    else r["stale_first"] in (0, 1)
                    and r["stale_first"] <= r["stale_page"]
                    and r["stale_first"] + r["reply_first"] <= 1
                ),
                "invalid reply or stale coverage",
            )
            if task in ("span", "update"):
                check(
                    r["first_evidence"] == r["reply_first"] == r["first_required"],
                    "single-page evidence mismatch",
                )
            if task == "related":
                check(
                    r["first_evidence"] + r["reply_first"] == r["first_required"],
                    "two-hop page mismatch",
                )

    def summary(docs):
        return dict(
            all_queries=_coverage([r for d in docs for r in d["answers"]]),
            first_query=_coverage([d["answers"][0] for d in docs]),
        )

    return dict(
        overall=summary(records),
        tasks={k: summary([d for d in records if d["task"] == k]) for k in linked.TASKS},
        languages={k: summary([d for d in records if d["domain"] == k]) for k in linked.LANGUAGES},
    )


def linked_aggregate(parts):
    method = _check(parts)
    report = linked.linked_aggregate(parts)
    report["coverage"] = _summaries(report["records"], method)
    return _mark(report, method)


def _publish(out, identity, parts, workers):
    links = linked_aggregate([x["linked"] for x in parts])
    private = {"linked": links.pop("records")}
    public = dict(checkpoint=identity, split="development", linked=links, **workers)
    if parts[0]["language"] is not None:
        language = aggregate([x["language"] for x in parts])
        for k in ("rows", "trials", "constructed"):
            private["language" if k == "rows" else k] = language.pop(k)
        if links["head_off"]:
            language["head_off_minus_live_nll"] = frozen._head_effect(private["language"])
        public["language"] = language
    if parts[0].get("position") is not None:
        rows = sorted(
            [r for p in parts for r in p["position"]],
            key=lambda r: (dev.DOMAINS.index(r["identity"]["domain"]), r["identity"]["id"]),
        )
        public["posthoc"] = position.summarize(
            rows, private["trials"], links["decoder"], bool(identity["copy_dim"])
        )
        private["posthoc"] = rows
    out.mkdir()
    files = frozen._write(out, {"aggregate.json": public, "rows.json": private})
    frozen._complete(out, files)
    return dict(
        directory=out.name,
        checkpoint=identity,
        aggregate=files["aggregate.json"],
        complete=sha(out / "complete.json"),
    )


def _execute(args, rank, world):
    start = time.perf_counter()
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        check(not any(args.out.iterdir()), "use fresh output")
        with (args.out / "running").open("x") as f:
            f.write("frozen route audit\n")
    dist.barrier()
    device = torch.device("cuda", rank)
    observer = observer_id()
    code = source_id()
    check(all(x == code for x in frozen._gather(code)), "inconsistent route audit source")
    entries, seen = [], set()
    for i, path in enumerate(args.checkpoint):
        began = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        model, ident = frozen.load(path, args.data, device, rank)
        method = _method(model)
        check(
            ident["model"] == "research" and ident["sha256"] not in seen,
            "expected distinct frozen research checkpoints",
        )
        seen.add(ident["sha256"])
        ident = dict(ident, observer=observer, route_evaluator=code, retrieval=method)
        off = bool(args.head_off and getattr(model.cfg, "copy_dim", 0))
        if rank == 0:
            print("frozen development routing", i, ident, flush=True)
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        ):
            link = linked_evaluate(model, args.data, rank, world, args.oracle, head_off=off)
            language = (
                evaluate(model, args.data, rank, world, 16384, args.retrieve, head_off=off)
                if args.language or args.retrieve
                else None
            )
            layouts = (
                position.evaluate(model, args.data, rank, world, _Observer)
                if args.position
                else None
            )
        torch.cuda.synchronize(device)
        parts = frozen._gather(
            dict(
                linked=link,
                position=layouts,
                language=language,
                seconds=time.perf_counter() - began,
                gib=torch.cuda.max_memory_reserved(device) / 2**30,
            )
        )
        if rank == 0:
            workers = dict(
                world=world,
                precision="bf16",
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                peak_reserved_gib=max(p["gib"] for p in parts),
                worker_seconds=max(p["seconds"] for p in parts),
            )
            entries.append(_publish(args.out / f"{i:03d}", ident, parts, workers))
            print("verified route summary", entries[-1]["aggregate"], flush=True)
        del model, link, language, layouts, parts
        torch.cuda.empty_cache()
        dist.barrier()
    if rank == 0:
        index = dict(
            split="development",
            oracle=args.oracle,
            head_off_requested=args.head_off,
            language=bool(args.language or args.retrieve),
            retrieve=args.retrieve,
            position=args.position,
            entries=entries,
            seconds=time.perf_counter() - start,
        )
        files = frozen._write(args.out, {"index.json": index})
        files.update({p["directory"] + "/complete.json": p["complete"] for p in entries})
        frozen._complete(args.out, files)
        (args.out / "running").unlink()
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", action="extend", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--language", action="store_true")
    parser.add_argument(
        "--retrieve", action="store_true", help="include the bilingual binding panel"
    )
    parser.add_argument("--head-off", action="store_true")
    parser.add_argument("--position", action="store_true", help="post hoc page shift and order")
    args = parser.parse_args()
    args.retrieve |= args.position
    os.umask(0o077)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    check(
        world == torch.cuda.device_count() == 8 and rank == int(os.environ["RANK"]),
        "one 8-H100 node required",
    )
    torch.cuda.set_device(rank)
    check(
        "H100" in torch.cuda.get_device_name(rank) and torch.cuda.is_bf16_supported(),
        "H100 BF16 required",
    )
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        _execute(args, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
