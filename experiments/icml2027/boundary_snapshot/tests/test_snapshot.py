from pathlib import Path
import tempfile
from unittest import TestCase, mock
import boundary_snapshot as b


def items(step):
    k, s = b.STOPS[step]
    start = s.start - 1 if step != s.end else s.start + 119

    def mark(n, code):
        return dict(
            world=8,
            seed=42,
            step=n,
            hours=n / 10,
            pins=[n],
            tokens=b.positions(n),
            source=b.SOURCE,
            release_sha256=b.RELEASE,
            inventory=b.INVENTORY,
            sha256=code * 64,
            replays={str(k): {"step": s.start + 1}},
            recipe=dict(
                arm="F1",
                cycle=4,
                seed=42,
                id="iterative-v4-f1-s42",
                architecture=dict(rounds=1, hierarchy=False),
            ),
        )

    prior, now = mark(start, "a"), mark(step, "b")
    dev = dict(
        split="development",
        world=8,
        span=s.width,
        decoder="ar",
        retrieve=True,
        causal=4,
        metrics=dict(long=dict(nll=4)),
        hours=now["hours"],
    )
    if step == s.end:
        dev["promotion"] = True
    return (
        prior,
        now,
        dev,
        dict(
            stage=k,
            width=s.width,
            first=s.start + 20,
            last=s.start + 119,
            warmup=20,
            measured=100,
        ),
        now["replays"][str(k)].copy(),
    )


def log(n, dt):
    return dict(
        step=n,
        width=65536,
        stage=1,
        batch=16,
        seconds=dt,
        hours=n / 10,
        tokens=b.positions(n),
        throughput=65536 * 16 / dt,
        board_gib=9,
        peak_board_fraction=0.15,
        mean_board_fraction=0.1,
        mean_gpu_busy=0.8,
        grad=0.2,
        objective=4.0,
    )


class TestSnapshot(TestCase):
    def test_positions(self):
        self.assertEqual(
            [b.positions(i) for i in (8834, 10882, 11394, 11650, 11778)],
            [4631290880, 6778774528, 7852516352, 8926258176, 10000000000],
        )

    def test_all_pins(self):
        for n in b.STOPS:
            r = items(n)
            self.assertEqual(b.validate_sidecars("F1", n, "b" * 64, *r), r[0]["step"])
            if n == b.STOPS[n][1].end:
                r[2]["promotion"] = False
                with self.assertRaises(ValueError):
                    b.validate_sidecars("F1", n, "b" * 64, *r)
                r[1]["blocked"] = n
                self.assertEqual(
                    b.validate_sidecars("F1", n, "b" * 64, *r), r[0]["step"]
                )

    def test_wrong_views(self):
        for side, field, bad in (
            (0, "step", 8833),
            (0, "blocked", 8834),
            (1, "source", "d" * 64),
            (1, "hours", 22),
            (1, "tokens", 55),
            (1, "sha256", "a" * 64),
            (2, "split", "other"),
            (2, "retrieve", 1),
            (2, "promotion", False),
            (2, "span", 4096),
            (2, "decoder", "diffusion"),
            (2, "causal", float("inf")),
            (3, "last", 8955),
            (4, "step", 8834),
        ):
            r = items(8954)
            r[side][field] = bad
            with self.assertRaises(ValueError, msg=field):
                b.validate_sidecars("F1", 8954, "b" * 64, *r)

    def test_binary(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "checkpoint"
            p.write_bytes(b"generated")
            ref = b.file_hash(p)
            self.assertEqual(b.verify_payload(p, ref), 9)
            link = Path(d) / "alias"
            link.symlink_to(p)
            with self.assertRaises(ValueError):
                b.verify_payload(link, ref)
            with mock.patch.object(
                b, "signature", side_effect=[(1, 2, 9, 1), (1, 2, 9, 2)]
            ):
                with self.assertRaises(ValueError):
                    b.verify_payload(p, ref)
            p.write_bytes(b"generated!")
            with self.assertRaises(ValueError):
                b.verify_payload(p, ref)

    def test_update_clock(self):
        rows = [log(8953, 2), log(8954, 4)]
        rows[0]["mean_gpu_busy"] = 0.5
        r = b.stats(rows, 8952, 8954)
        self.assertAlmostEqual(r["endpoint_busy"], 0.7)
        self.assertEqual(r["optimizer_gpu_hours"], 6 / 450)
        self.assertEqual(r["positions"], 2097152)
        rows[0]["mean_gpu_busy"] = None
        self.assertIsNone(b.stats(rows, 8952, 8954)["endpoint_busy"])
        rows[1]["throughput"] = 1
        with self.assertRaises(ValueError):
            b.stats(rows, 8952, 8954)

    def test_alignment(self):
        rows = [log(8953, 2), log(8954, 4)]
        events = [
            (
                b"",
                dict(
                    event="update", step=r["step"], hours=r["hours"], epoch=10 * (i + 1)
                ),
            )
            for i, r in enumerate(rows)
        ]
        discarded = (b"", dict(events[0][1], hours=42))
        self.assertEqual(b.aligned(rows, [discarded] + events), [(8, 10), (16, 20)])
        with self.assertRaises(ValueError):
            b.aligned(rows, events[:1])
        with self.assertRaises(ValueError):
            b.aligned(rows, events[:1] + events)
        events[1][1]["epoch"] = 13
        with self.assertRaises(ValueError):
            b.aligned(rows, events)
        rows[1]["dev"] = 4
        self.assertEqual(b.aligned(rows, events), [(8, 10)])

    def test_hardware_and_step_binding(self):
        for arm, n, sha in [
            ("F0", 8954, "a" * 64),
            ("H1", 8954.0, "a" * 64),
            ("F2", 10880, "a" * 64),
            ("F1", 8954, "A" * 64),
        ]:
            with self.assertRaises(ValueError):
                b.ident(arm, n, sha)


class AggregateTest(TestCase):
    def test_frozen_first_profile(self):
        from boundary_snapshot.report import report, verify
        from copy import deepcopy

        data = report()
        for a in b.cost.ROLES:
            x = data[a, 8954]
            verify(x)
            for field in ("checkpoint", "updates_sha256", "protocol", "implementation"):
                y = {**x, field: "invalid"}
                with self.assertRaises(ValueError):
                    verify(y)
            y = deepcopy(x)
            y["interval"]["positions"] += 1
            with self.assertRaises(ValueError):
                verify(y)
            y = deepcopy(x)
            y["periodic"]["mean_busy"] = 1.1
            with self.assertRaises(ValueError):
                verify(y)

    def test_synthetic_link(self):
        from boundary_snapshot.report import report, verify
        from copy import deepcopy

        prior = report()["F2", 8954]
        d = deepcopy(prior)
        d.update(
            step=10882,
            previous=8954,
            positions=b.positions(10882),
            previous_checkpoint=prior["checkpoint"],
            checkpoint="f" * 64,
            reported_gate=True,
        )
        d["sidecars"].update(
            extra="d" * 64, previous=prior["sidecars"]["current"], current="c" * 64
        )
        x = d["interval"]
        count = 10882 - 8954
        x.update(
            updates=count,
            positions=count * 1048576,
            positions_per_second=count * 1048576 / x["seconds"],
        )
        d["cumulative_trainer_gpu_hours"] += 5
        d["cumulative_optimizer_gpu_hours"] += x["optimizer_gpu_hours"]
        verify(d, prior)
        for k in ["previous", "extra"]:
            new = deepcopy(d)
            del new["sidecars"][k]
            with self.assertRaises(ValueError):
                verify(new, prior)
        new = deepcopy(d)
        new["previous_checkpoint"] = "2" * 64
        with self.assertRaises(ValueError):
            verify(new, prior)
        new = deepcopy(d)
        new["cumulative_optimizer_gpu_hours"] += 1
        with self.assertRaises(ValueError):
            verify(new, prior)
