"""Trained F2 numerical agreement on generated token IDs. CPU only."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from donor_65 import run as parent
from dual_greedy import Loss, Projection, Session, check
from dual_greedy.f2 import F2
from dual_greedy.tests.test_greedy import dense, empirical
from data import sha
from window_gain import digest

HERE = Path(__file__).resolve().parent
FROZEN = {
    "decoder_checks/DESIGN.md": "482baa8e8872bea7044fe1e87d5d2725d6d45a3279c08a5d7dd19b31c4cbecc1",
    "dual_greedy/__init__.py": "2dc1e0c04272dc2d06bae488abf280dec0cb2fa32b93af46472f39834db213dd",
    "dual_greedy/f2.py": "af9e0f3270b2992028818ae7dfbd71bfaddceca63db9c5fee3b03256b080cdd3",
    "dual_greedy/tests/test_greedy.py": "409ac01ff0483b8f6f8d32ba96197fc5ecbd51020115b58b775ffce9f2d2e018",
}
CK = "293740bfc08dccd0254400bf936047872f4c88b0e16afaa88397505fc578bef9"
ALIGNED = (4096, 65280)


def build(length):
    check(type(length) is int and length in ALIGNED, "unregistered generated length")
    x = np.random.Generator(np.random.PCG64(42 + length)).integers(
        16, 8192, size=length + 28
    )
    x[-16:] = x[32:48]
    prefix = x.tolist()
    check(
        [i for i in range(len(prefix) - 16) if prefix[i : i + 16] == prefix[-16:]]
        == [32],
        "ambiguous motif",
    )
    return prefix, prefix[48:52]


def model_for(root):
    check(all(sha(HERE.parent / f) == h for f, h in FROZEN.items()), "reference drift")
    check(
        torch.get_num_threads() == 1 and not torch.cuda.is_initialized(),
        "require CPU and one thread",
    )
    prior = parent.read(parent.BASE, parent.PARENT)
    win = parent.window
    ticket = win.read(
        win._file(root / "locks" / win.campaign.VERSION, win.TICKET + ".json")
    )
    check(
        win.commitment(ticket) == win.TICKET and ticket["panel"] == win.layout.PANEL,
        "changed training round",
    )
    receipt, _ = win.take(root, "F2", 8954, ticket, CK)
    check(
        receipt == prior["readers"]["F2"] and not receipt["blocked"],
        "development receipt",
    )
    net, identity = parent.load(
        root / "results/iterative-v4-f2-s42/step-008954.pt", CK, 65536
    )
    check(
        identity["cycle"] == 4
        and identity["seed"] == 42
        and identity["arm"] == "F2"
        and identity["step"] == 8954
        and sum(x.numel() for x in net.parameters()) == 200693283
        and all(x.device.type == "cpu" for x in net.parameters()),
        "model identity",
    )
    return net


class Capture(F2):
    def emit(self):
        self.last = super().emit()
        return self.last


def decision(errors):
    return (
        errors["native_base_disagreements"] == errors["sparse_disagreements"] == 0
        and errors["max_native_nats"] <= 2e-4
        and errors["max_dense_nats"] <= 1e-10
        and errors["replay_equal"]
        and errors["forced_match"]
        and errors["max_prior_error"] <= 1e-10
    )


def compare(net, length):
    prefix, force = build(length)
    seen = prefix.copy()
    v = net.cfg.text_vocab
    reader = Capture(net)
    session = Session(reader, prefix, horizon=65536)
    reference = None
    for i in range(0, length, 4096):
        x = torch.tensor([prefix[i : min(length, i + 4096)]], dtype=torch.long)
        reference = net.commit(x, reference, seeds=42)
    saved = []
    err = peak = odds = drift = 0.0
    wrong = basewrong = 0
    for i in range(10):
        slot = len(seen) % 32
        partial = torch.tensor([seen[-slot:]], dtype=torch.long) if slot else None
        native = net.predict(reference, generate=False, prefix=partial)[0][0].float()
        native_loss = -native.log_softmax(-1).numpy()
        best = int(native.argmax())
        postings = session.index.lookup()
        oracle = empirical(seen, v)
        item = (
            next(session.teacher_forced(force[i : i + 1]))
            if i < 4
            else next(session.generate(1))
        )
        check(
            item.position == len(seen)
            and item.id == (force[i] if i < 4 else item.greedy)
            and item.lexical == bool(oracle.any()),
            "changed order",
        )
        pred = Projection(reader.last, v, postings, item.prior_log_odds)
        target = dense(reader.last, oracle, odds)
        check(
            np.isfinite(target).all()
            and np.allclose(target.sum(1), 1, atol=1e-11, rtol=0),
            "dense distribution",
        )
        drift = max(drift, abs(odds - item.prior_log_odds))
        wrong += sum(
            int(pred.greedy(rule) != int(arr.argmax()))
            for rule, arr in zip(Loss._fields, target, strict=True)
        )
        basewrong += int(pred.greedy("base") != best)
        for token in (item.id, best):
            vals = pred.scores(token)
            peak = max(peak, abs(vals.base - float(native_loss[token])))
            check((target[:, token] > 0).all(), "oracle underflow")
            err = max(
                err, float(np.max(np.abs(np.asarray(vals) + np.log(target[:, token]))))
            )
        check(
            item.nll == pred.scores(item.id) and item.greedy == pred.greedy(),
            "changed update",
        )
        odds += math.log(target[1, item.id]) - math.log(target[0, item.id])
        saved.append(item)
        seen.append(item.id)
        if slot == 31:
            reference = net.commit(
                torch.tensor([seen[-32:]], dtype=torch.long), reference, seeds=42
            )
    replay = list(
        Session(F2(net), prefix, horizon=65536).teacher_forced([e.id for e in saved])
    )
    r = dict(
        prefix=len(prefix),
        steps=10,
        teacher_forced=4,
        generated=6,
        lexical_active=sum(t.lexical for t in saved),
        max_native_nats=peak,
        max_dense_nats=err,
        max_prior_error=drift,
        native_base_disagreements=basewrong,
        sparse_disagreements=wrong,
        compared_rules=40,
        forced_match=all(t.lexical for t in saved[:4]),
        replay_equal=saved == replay,
        max_candidates=max(t.candidates for t in saved),
    )
    r["passed"] = bool(decision(r))
    return r


def run(root):
    net = model_for(root)
    with (
        torch.no_grad(),
        torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
    ):
        rows = [compare(net, n) for n in ALIGNED]
    return dict(
        split="synthetic",
        seed=42,
        checkpoint=CK,
        step=8954,
        profile=parent.PARENT,
        arm="F2",
        torch=str(torch.__version__),
        numpy=np.__version__,
        precision="cpu-bf16",
        frozen=FROZEN,
        code=digest(
            [
                sha(Path(__file__)),
                sha(HERE.parent / "suffix_cache/engine.py"),
                sha(HERE.parent / "suffix_cache/index.py"),
            ]
        ),
        results=rows,
        passed=all(r["passed"] for r in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(parser.parse_args().root), indent=2, sort_keys=True, allow_nan=False
        )
    )
