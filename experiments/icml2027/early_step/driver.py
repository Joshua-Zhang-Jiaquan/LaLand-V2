"""Two CPU mirrors of the first updates at 16K and 65K. No outside training inputs."""

from contextlib import ExitStack, contextmanager
import math
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import distributed as dist

from confirmation_training.binding import bind
from cycle_four import replay
from data import check
from generated_device import audit, build, compare
from generated_step import driver
from state_loop import model, recipe
from state_observe import teacher_hash
from stream_c4.optimizer import loss_record
import stream_state
from stream_update.adapter import CpuAutocast
from stream_update.state import fingerprint
from sustained_step.engine import _snapshot
from training import train

from .rows import Generated, PACKED_FIRST, STREAM_FIRST

CPU = torch.device("cpu")


def machine(reuse, path=None):
    """Substitute only the student constructor in the generated initialization."""
    if not reuse:
        return build.build(CPU, False, path)
    alternate = SimpleNamespace(
        make=lambda arm, size: stream_state.make(arm, "both", size), preset=model.preset
    )
    paired = bind(build._models, model=alternate)
    result = bind(build.build, _models=paired)(CPU, False, path)
    result.candidate = True
    return result


class Observe:
    def __init__(self, state, rows):
        self.ddp = state.ddp
        self.student = state.ddp.module
        self.teacher = train.Targets(self.student.cfg, state.teacher, None)
        self.rows = rows
        self.reuse = state.candidate
        self.expected = train.placements(rows.rows, dist.get_rank(), 2, rows.packed)
        self.phases = ("inputs", "targets", "forward", "backward") * len(self.expected)
        self.index = 0
        self.tape = []
        self.stack = ExitStack()

    def targets(self, data, members, rows, seeds):
        answers = self.teacher(data, members, rows, seeds)
        s = len(self.tape)
        check(data is self.rows and members == self.expected[s]
              and seeds == [42 + 64 * data.step + i for i in members]
              and set(answers) == {"teacher", "seeds"} and answers["seeds"] is seeds,
              "row or teacher mismatch")
        ids, mask, times, weight = rows
        check(not mask.any() and times.eq(1).all(), "expected AR inputs")
        for j, i in enumerate(members):
            raw, gold = data.get(i)
            expect = torch.from_numpy(gold) if gold.any() else torch.ones(data.width)
            check(torch.equal(ids[j], torch.from_numpy(raw))
                  and torch.equal(weight[j].flatten(), expect.float()), "wrong generated data")
        record = dict(members=members, seeds=seeds, inputs=fingerprint(
            dict(ids=ids, mask=mask, time=times, weight=weight, teacher=answers["teacher"])
        ))
        self.tape.append(record)
        return answers

    @contextmanager
    def section(self, trace, phase):
        check(trace is None and phase == self.phases[self.index], "unexpected phase")
        self.index += 1
        if phase == "forward":
            self.lease = self.stack.enter_context(stream_state.row_scope(self.student))
        if phase in ("forward", "backward"):
            check(self.ddp.require_backward_grad_sync == (len(self.tape) == len(self.expected)),
                  "changed DDP schedule")
        yield
        if phase == "backward":
            self.stack.close()
            check(getattr(self.student, "_lease", None) is None, "escaped cast")
            if self.reuse:
                check(self.lease.casts == self.lease.backward == 1
                      and min(self.lease.forward, self.lease.replay) > 0, "cast coverage")
            else:
                check(self.lease is None, "native cast changed")
            self.tape[-1]["gradient"] = compare.fingerprint(audit.gradients(self.student))

    def update(self, state, cfg, count):
        data = self.rows
        active = SimpleNamespace(**dict(vars(cfg), stream={"128": [64, 2]}))
        lr = cfg.lr(data.step, replay.TOKENS[data.step])
        for group in state.opt.param_groups:
            group["lr"] = lr
        backward = bind(train.backward, execution=self, torch=CpuAutocast())
        update = bind(train.update, backward=backward)
        with self.stack:
            result = update(self.ddp, state.opt, data, 0, data.width, data.batch, data.step,
                            CPU, active, self.targets)
        expected = (0, 16384, 32) if data.packed else (1, 65536, 16)
        record = loss_record(result)
        check(train.STEPS[data.step - 1] == expected and self.index == len(self.phases)
              and len(self.tape) == len(self.expected) and record["lr"] == lr
              and record["answer_count"] == data.batch * 4
              and record["packed"] == (cfg.policy if data.packed else None)
              and record["width"] == 128 and record["batch"] == data.batch
              and record["state_loss"] > 0 and record["grad"] > 0
              and all(math.isfinite(v) for k, v in record.items() if k != "packed")
              and teacher_hash(state.teacher) == state.teacher_pin, "invalid update")
        gathered = train.gather(self.tape)
        ids = [i for rows in gathered for item in rows for i in item["members"]]
        check(sorted(ids) == list(range(data.batch)), "global row coverage")
        check(gathered[0][-1]["gradient"] == gathered[1][-1]["gradient"]
              and (data.packed or gathered[0][0]["gradient"] != gathered[1][0]["gradient"]),
              "rank gradient mismatch")
        audit.inventory(self.student, state.opt, count)
        return train.consensus(dict(
            step=data.step, data=data.digest(), ranks=gathered, metrics=record,
            after=_snapshot(state, count),
        ))


def path(start, reuse, cfg):
    check(start in (PACKED_FIRST, STREAM_FIRST, STREAM_FIRST + 2)
          and (not reuse or start != PACKED_FIRST), "invalid early diagnostic")
    d1, d2 = (Generated(k, tiny=True) for k in (start, start + 1))
    check(d1.packed == d2.packed == (start == PACKED_FIRST), "wrong input")
    with TemporaryDirectory() as folder:
        state = machine(reuse)
        original = dict(initial=state.initial, teacher=state.teacher_pin)
        a = Observe(state, d1).update(state, cfg, 1)
        # The checkpoint is local to rank zero on the same host.
        shared = train.gather(folder)[0]
        build.save(state, shared)
        b = Observe(state, d2).update(state, cfg, 2)
        del state
        resumed = machine(reuse, shared)
        dist.barrier()
        check(resumed.initial == {k: v for k, v in a["after"].items() if k != "clipped"}
              and resumed.teacher_pin == original["teacher"], "restart changed initial state")
        check(Observe(resumed, d2).update(resumed, cfg, 2) == b, "second step changed")
    return dict(**original, updates=[a, b], restart_exact=True)


def run():
    driver._cpu()
    check(dist.get_world_size() == 2 and dist.get_backend() == "gloo", "CPU mirrors only")
    cfg = recipe.Recipe(**recipe.design("D2"))
    check(cfg.policy is not None and cfg.stream.get("65536", [4096, 16]) == [4096, 16],
          "short stage policy")
    packed = path(PACKED_FIRST, False, cfg)
    native = path(STREAM_FIRST, False, cfg)
    candidate = path(STREAM_FIRST, True, cfg)
    check(native == candidate and packed["teacher"] == native["teacher"]
          and packed["initial"] == native["initial"], "early D2 mismatch")
    later = path(STREAM_FIRST + 2, False, cfg)
    check(later == path(STREAM_FIRST + 2, True, cfg)
          and native["initial"] == later["initial"] and native["teacher"] == later["teacher"],
          "different update when synchronizing the linked row")
    return train.consensus(dict(
        version="early-d2-v2", stream_linked_second=later, backend="gloo", world=2, arm="D2", seed=42,
        generated=True, torch=str(torch.__version__), training_credit=0,
        packed=packed, stream=native, stream_candidate_exact=True,
    ))


_rank = bind(driver._rank, run=run)
