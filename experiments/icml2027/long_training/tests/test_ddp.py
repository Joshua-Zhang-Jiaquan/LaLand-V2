"""Two real CPU Gloo workers, miniature streams and recoverable Adam state."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import architecture
from data import read, bundle_path, bundles
from training import execution, qualification, store, train
from training.config import Recipe
from long_training import contract as c, evidence as ev, policy


class Rows:
    def __init__(self):
        self.x = torch.randint(96, (8, 256), generator=torch.Generator().manual_seed(23))
        self.a = torch.zeros_like(self.x, dtype=torch.bool)
        self.rows = [dict(task="plain", answers=[]) for i in range(8)]
        for i in (3, 4):
            self.rows[i] = dict(task="span", answers=[[96, 100], [192, 196]])
            self.a[i, 96:100] = True
            self.a[i, 192:196] = True

    def get(self, i):
        return self.x[i].numpy(), self.a[i].numpy()


def ddp_rank(rank, url, out):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=url)
    try:
        rows = Rows()
        recipe = Recipe(
            id="tiny-ddp",
            steps=c.PROFILE,
            model="research",
            answer_weight=0.05,
            architecture=dict(retrieval="lexical", supervision="none", copy_dim=64),
        )
        cfg = architecture.preset(
            "tiny", **recipe.architecture, ce_chunk=32, encoder_layers=1, denoiser_layers=1
        )
        verified = {bundle_path(out, s).name: c.digest(s) for s, *_ in bundles() if s <= c.FIRST}
        for plan in (policy.Schedule("whole", 256, 32, 1, 1), policy.Schedule("segment", 64, 32)):
            torch.manual_seed(53)
            base = architecture.build_model(cfg)
            candidate = policy.ScheduledModel(cfg, {256: plan})
            candidate.load_state_dict(base.state_dict())
            opts = SimpleNamespace(**{**recipe.fixed(), "stream": {"256": [plan.segment, 4]}})

            def wrap(model):
                ddp = DDP(model, broadcast_buffers=False, gradient_as_bucket_view=True)
                return ddp, train.optimizer(ddp, False)

            reference, net = wrap(base), wrap(candidate)

            def update(pair, step, trace=None):
                for group in pair[1].param_groups:
                    group["lr"] = recipe.lr(step, c.TOKENS[step])
                # The CPU tests use miniature shapes and have no GPU telemetry.
                return train.update(
                    *pair,
                    rows,
                    (step - c.FIRST) * 4,
                    256,
                    4,
                    step,
                    torch.device("cpu"),
                    opts,
                    lambda bundle, idx, values, seeds: dict(seeds=seeds),
                    trace,
                )

            normal = update(reference, c.FIRST)
            first = update(net, c.FIRST)
            assert first["objective"] == pytest.approx(normal["objective"], rel=2e-6)
            torch.testing.assert_close(
                base.state_dict(), candidate.state_dict(), rtol=2e-6, atol=1e-7
            )
            torch.testing.assert_close(
                ev.gradients(net[0]), ev.gradients(reference[0]), rtol=2e-6, atol=1e-9
            )
            # Only the synthetic Adam cursor is lifted to the real boundary.
            for state in net[1].state.values():
                state["step"].fill_(c.FIRST)
            meta = dict(
                step=c.FIRST,
                tokens=c.TOKENS[c.FIRST],
                hours=1.0,
                data=verified,
                replays={"0": {}},
                policy=plan.mode,
            )
            path = out / plan.mode / "step-008835.pt"
            if rank == 0:
                path.parent.mkdir()
                store.publish(path, candidate, net[1], meta)
            dist.barrier()
            trace = execution.Trace(torch.device("cpu"))
            assert hasattr(
                trace, "mass_checks"
            ), "Requires the frozen mass-audit training release"
            observed = update(net, c.REPLAY, trace)
            recorded = trace.finish(*net)
            assert (
                recorded["mass_audit"]["coordinates"] > 0
                and not recorded["mass_audit"]["flagged"]
            )
            states = deepcopy((candidate.state_dict(), net[1].state_dict()))

            def sample():
                return qualification.sample(*net), ev.gradients(net[0])

            values = sample()
            h = read(path.parent / "latest.json")["sha256"]
            got = c.restore(
                path, h, candidate, net[1], recipe, dict(policy=plan.mode), c.FIRST, verified
            )
            assert got == meta
            assert all(p.grad is None for p in candidate.parameters())
            replay = update(net, c.REPLAY)
            record = ev.compare(
                dict(observed, peak_board_fraction=0.8),
                dict(replay, peak_board_fraction=0.8),
                values,
                sample(),
            )
            assert record["max_abs"] == record["gradient_max_abs"] == 0
            torch.testing.assert_close(
                states, (candidate.state_dict(), net[1].state_dict()), rtol=0, atol=0
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_two_rank_update_and_replay(tmp_path):
    torch.multiprocessing.spawn(
        ddp_rank, args=((tmp_path / "init").as_uri(), tmp_path), nprocs=2, join=True
    )
