"""Document data parallelism only. Never sum gradients a second time."""

import os

import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullStateDictConfig,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy

from .hl_checkpoint import gather, rank, world
from .muir import Muir
from .probe import live_target


def initialize(cpu=False):
    device = torch.device("cpu" if cpu else "cuda:" + os.environ.get("LOCAL_RANK", "0"))
    if not cpu:
        if not torch.cuda.is_available():
            raise ValueError("Native CUDA BF16 devices required for H/L")
        torch.cuda.set_device(device)
    if int(os.getenv("WORLD_SIZE", "1")) > 1 and not dist.is_initialized():
        dist.init_process_group("gloo" if cpu else "nccl")
    if world() > 16:
        raise ValueError("At most 16 GPUs")
    target = live_target(device, True) if not cpu else dict(device="cpu", world=world())
    if not cpu:
        x = torch.ones(16, 16, device=device, dtype=torch.bfloat16)
        y = x @ x
        if world() > 1:
            dist.all_reduce(y)
        if not (y == 16 * world()).all():
            raise ValueError("BF16 collective failed")
    return device, target


def layout(config, micro):
    local = int(os.getenv("LOCAL_WORLD_SIZE", "1"))
    if micro < 1 or config["windows"] % (world() * micro):
        raise ValueError("Global window count must be divisible by microbatch and world")
    sharded = config["size"] == "full"
    if sharded and (local != 8 or world() not in (8, 16)):
        raise ValueError("Full H/L requires one or two 8-GPU nodes")
    return dict(
        world=world(),
        local=local,
        sharded=sharded,
        micro=micro,
        accumulation=config["windows"] // (micro * world()),
    )


def wrap(model, device, sharded, frozen=False):
    if sharded:
        strategy = ShardingStrategy.HYBRID_SHARD if world() > 8 else ShardingStrategy.FULL_SHARD
        return FSDP(
            model,
            device_id=device,
            use_orig_params=True,
            sharding_strategy=strategy,
            auto_wrap_policy=ModuleWrapPolicy({Muir}),
            sync_module_states=True,
            limit_all_gathers=True,
        )
    model = model.to(device)
    if world() > 1 and not frozen:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
    return model


def full_state(model):
    if isinstance(model, FSDP):
        with FSDP.state_dict_type(
            model,
            StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
        ):
            return model.state_dict()
    return getattr(model, "module", model).state_dict() if not rank() else {}


def synchronize_count(n, device):
    total = torch.tensor(n, device=device, dtype=torch.int64)
    if world() > 1:
        dist.all_reduce(total)
    return total.item()


def buckets(groups, sharded):
    # The same number and order of forward/backward calls on all ranks.
    keys = set().union(*gather(list(groups)))
    for k in sorted(keys):
        if groups.get(k):
            yield groups[k], True
        else:
            yield (
                [
                    dict(
                        ids=[0, 0],
                        active=[False, False],
                        document="padding",
                        offset=0,
                        source="en_cc",
                    )
                ],
                False,
            )
