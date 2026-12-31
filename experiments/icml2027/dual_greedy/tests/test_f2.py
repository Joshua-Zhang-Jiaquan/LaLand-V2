"""Separate CPU smoke comparison with a genuinely executed tiny F2."""

import unittest

import numpy as np

from dual_greedy import Projection, Session
from dual_greedy.tests.test_greedy import dense, empirical


def tiny(bf16):
    import torch
    from cycle_four import model
    from dual_greedy.f2 import F2

    class Captured(F2):
        calls = 0

        def emit(self):
            self.calls += 1
            self.emission = super().emit()
            return self.emission

    if torch.get_num_threads() != 1:
        raise ValueError("one CPU thread required")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(42)
        net = model.make("F2", "tiny").eval()
        prompt = list(range(8)) * 11 + [0, 1, 2, 3]
        reader = Captured(net)
        error, oracle, id_errors, active = 0.0, 0.0, 0, 0
        generated = []
        with torch.autocast(
            "cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False
        ):
            s = Session(reader, prompt)
            history = list(prompt)
            state = net.commit(torch.tensor([prompt[:64]]), seeds=42)
            for i in range(12):
                k = len(history) % 32
                partial = torch.tensor([history[-k:]], dtype=torch.long) if k else None
                scores = net.predict(state, generate=False, prefix=partial)[0][
                    0
                ].float()
                native = -scores.log_softmax(-1).numpy()
                row = s.index.lookup()
                item = (
                    next(s.teacher_forced([(4 + i) % 8]))
                    if i < 3
                    else next(s.generate(1))
                )
                generated.append(item.id)
                active += item.lexical
                sparse = Projection(
                    reader.emission, net.cfg.text_vocab, row, item.prior_log_odds
                )
                ref = dense(
                    reader.emission,
                    empirical(history, net.cfg.text_vocab),
                    item.prior_log_odds,
                )
                measured = np.array(
                    [sparse.scores(j) for j in range(net.cfg.text_vocab)]
                ).T
                oracle = max(oracle, float(np.max(np.abs(measured + np.log(ref)))))
                error = max(error, float(np.max(np.abs(measured[0] - native))))
                id_errors += int(sparse.greedy("base") != scores.argmax().item())
                assert item.greedy == ref[3].argmax() and (
                    i < 3 or item.id == item.greedy
                )
                history.append(item.id)
                if k == 31:
                    state = net.commit(torch.tensor([history[-32:]]), state, seeds=42)
                    assert reader.state.keys.size(1) * 16 == len(history)
            assert reader.calls == 12 and reader.position == 104
            assert any(reader.emission.valid)
            replay = Session(F2(net), prompt)
            again = list(replay.teacher_forced(generated))
            assert [x.id for x in again] == generated
            assert all(x.greedy == x.id for x in again[3:])
            assert next(Session(F2(net)).generate(1)).position == 0
    return dict(
        bf16=bf16,
        steps=reader.calls,
        lexical=active,
        max_fp64_oracle_nats=oracle,
        max_native_nats=error,
        native_base_id_disagreements=id_errors,
    )


class Adapter(unittest.TestCase):
    def test_native_free_run_commit(self):
        import torch
        from cycle_four import model
        from dual_greedy.f2 import F2

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.default_generator.manual_seed(93)
            net = model.make("F2", "tiny")
            with self.assertRaises(ValueError):
                F2(net)
            net.eval()
            prompt = list(range(9)) * 10
            reader = F2(net)
            session = Session(reader, prompt, rule="base")
            state = net.commit(torch.tensor([prompt[:64]]), seeds=42)
            _, full, _, _, complete = net.predict(
                state, prefix=torch.tensor([prompt[64:]]), return_state=True
            )
            actual = [step.id for step in session.generate(6)]
            self.assertEqual(actual, full[0, -6:].tolist())
            self.assertEqual(reader.position, 96)
            self.assertTrue(
                torch.equal(
                    net.predict(complete, generate=False)[0],
                    net.predict(reader.state, generate=False)[0],
                )
            )
            with self.assertRaises(ValueError):
                Session(reader)
            with self.assertRaises(ValueError):
                F2(model.make("F1", "tiny").eval())

    def test_tiny_f2(self):
        for bf16 in (False, True):
            with self.subTest(bf16=bf16):
                result = tiny(bf16)
                self.assertLess(result["max_fp64_oracle_nats"], 1e-10)
                self.assertLess(result["max_native_nats"], 2e-5)
                self.assertGreater(result["lexical"], 0)
                self.assertEqual(result["native_base_id_disagreements"], 0)


if __name__ == "__main__":
    import json

    print(json.dumps([tiny(False), tiny(True)], indent=2, allow_nan=False))
