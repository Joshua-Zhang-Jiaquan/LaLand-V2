"""One eight-H100 node. CPU collectives keep the seven waiting devices idle during timing."""

from datetime import timedelta
import gc
import os
import time

import torch
from torch import distributed as dist

from data import check, read
from evaluation import score_checkpoint
from finalist_dev import development, profiler
from . import contract as c, evidence


class Node:
    def __init__(self):
        self.rank = int(os.environ["LOCAL_RANK"])
        check(
            self.rank == int(os.environ["RANK"])
            and 0 <= self.rank < c.WORLD
            and int(os.environ["WORLD_SIZE"]) == torch.cuda.device_count() == c.WORLD
            and int(os.environ.get("LOCAL_WORLD_SIZE", "8")) == c.WORLD,
            "require one 8-H100 node",
        )
        torch.cuda.set_device(self.rank)
        self.device = torch.device("cuda", self.rank)
        check(
            "H100" in torch.cuda.get_device_name(self.device) and torch.cuda.is_bf16_supported(),
            "requires H100 BF16",
        )
        self.hardware = dict(
            device=torch.cuda.get_device_name(self.device),
            precision="bf16",
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpus=1,
        )

    def wait(self):
        dist.barrier()

    def gather(self, record):
        result = [None] * c.WORLD if self.rank == 0 else None
        dist.gather_object(record, object_gather_list=result, dst=0)
        return result

    def sync(self):
        torch.cuda.synchronize(self.device)

    def clean(self):
        gc.collect()
        torch.cuda.empty_cache()
        self.sync()


def one(node, root, path, plan, index, panel):
    item = plan["items"][index]
    start = time.perf_counter()
    model, ident = score_checkpoint.load(path, root, node.device, node.rank)
    c.model_identity(item, ident, plan["code"]["loader"])
    # Bind the actual opened sidecar to the CPU commitment as well as the loaded weights.
    side = read(path.with_suffix(".json"))
    check(
        side.pop("sha256") == item["sha256"] and c.digest(side) == item["metadata"],
        "loaded sidecar changed",
    )
    shard = development.shard(model, root, node.rank, checkpoint=item["sha256"])
    node.sync()
    workers = node.gather(
        dict(
            rank=node.rank,
            hardware=node.hardware,
            identity=ident,
            seconds=time.perf_counter() - start,
            shard=shard,
        )
    )
    if node.rank:
        del model
    node.clean()
    node.wait()
    result = None
    if node.rank == 0:
        rescore = development.aggregate([w["shard"] for w in workers], checkpoint=item["sha256"])
        began = time.perf_counter()
        serving = profiler.measure(
            model, panel, checkpoint=item["sha256"], expected_workload=plan["workload"]
        )
        node.sync()
        elapsed = time.perf_counter() - began
        result = dict(
            identity=ident,
            workers=workers,
            rescore=rescore,
            serving=serving,
            profile_seconds=elapsed,
            seconds=time.perf_counter() - start,
        )
        del model
        node.clean()
    node.wait()
    return result


def execute(node, *, root, paths, plan_path, expected, out):
    start = time.perf_counter()
    plan = c.load_plan(plan_path, expected)
    check(len(paths) == len(plan["items"]), "checkpoint input count")
    panel = None
    if node.rank == 0:
        actual, panel = c.inspect(
            paths, [r["sha256"] for r in plan["items"]], root, plan["workload"], prepare=False
        )
        check(plan == actual, "input order or metadata differs from registration")
        c.private_dir(out)
    node.wait()
    stored = {}
    for index in c.indices(plan):
        row = one(node, root, paths[index], plan, index, panel)
        if node.rank == 0:
            stored[index] = evidence.store(out, plan, index, row)
        del row
        node.wait()
    receipt = None
    if node.rank == 0:
        receipt = evidence.finish(out, plan, expected, stored, time.perf_counter() - start)
        evidence.verify(plan_path, expected=expected, out=out, receipt=receipt)
    node.wait()
    return receipt


def run(**kwargs):
    node = Node()
    dist.init_process_group("gloo", timeout=timedelta(minutes=90))
    try:
        return execute(node, **kwargs)
    finally:
        dist.destroy_process_group()
