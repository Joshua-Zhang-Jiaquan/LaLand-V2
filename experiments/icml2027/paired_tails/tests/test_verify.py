"""Generated metadata only. Exact commitment, coverage and geometry checks."""

from hashlib import sha256
import unittest

from paired_tails import Host, Tail, evidence, scan
from paired_tails.verify import recompute


def counts(**updates):
    return dict(dict.fromkeys(("en", "zh", "math", "qa"), 0), **updates)


class Verify(unittest.TestCase):
    def test_reference_bytes_and_native_credit(self):
        first = Tail("en_a", 2, 10, 1000, 300000)
        second = Tail("en_a", 3, 20, 1068, 275500)
        seats = [Host(11651, 8, "en"), Host(11651, 1, "en")]
        # The third, protected host retains nine native positions. Pin all
        # crop coordinates and both donor directions independently.
        args = ([second, first], seats, counts(en=9), counts(en=3))
        plan = recompute(*args)
        lines = (
            b'["en",11651,1,274432,[[2,10],25568,29664],[[2,10],29664,300000],'
            b"[[3,20],1068,5164],[[2,10],29664,300000]]"
            b"\n"
            b'["en",11651,8,274432,[[3,20],1068,5164],[[3,20],5164,275500],'
            b"[[2,10],25568,29664],[[3,20],5164,275500]]"
            b"\n"
        )
        self.assertEqual(plan["schedule_sha256"], sha256(lines).hexdigest())
        self.assertEqual(plan["affected_updates"], 1)
        self.assertEqual(plan["min_target_distance"], 266241)
        self.assertEqual(
            plan["total"],
            dict(
                ordinary_positions=1572864,
                native_strict=9,
                tails=2,
                long_enough=2,
                with_partner=2,
                host_pairs=1,
                placed=2,
                replaced=548864,
                crossed=8192,
                measured=8192,
                intact_strict=24583,
                exchanged_strict=16391,
            ),
        )
        self.assertEqual(plan, evidence(*args))

    def test_every_width_and_rounding(self):
        seats = [Host(11778, i, "zh") for i in (0, 15)]
        for tiles in range(66, 130):
            with self.subTest(tiles=tiles):
                tails = [
                    Tail("zh_x", i, 0, 100, 100 + tiles * 4096 + 4095) for i in (2, 1)
                ]
                args = (tails, seats, counts(), counts(zh=2))
                plan = recompute(*args)
                self.assertEqual(plan, evidence(*args))
                r = plan["total"]
                if tiles == 66:
                    self.assertEqual(r["long_enough"], 0)
                    self.assertIsNone(plan["min_target_distance"])
                    continue
                n = min(tiles, 128) * 4096
                k, m = r["crossed"] // 2, r["measured"] // 2
                self.assertEqual(k, ((n - 266240) // 8192) * 4096)
                self.assertEqual(n - m - (k - 1), 266241)
                self.assertEqual(r["intact_strict"], 2 * (n - 262145))
                self.assertEqual(r["exchanged_strict"], 2 * (m + 4095))

    def test_exact_tags_and_tied_lengths_with_limited_hosts(self):
        def make(g, tag, tiles):
            return Tail(tag, g, 0, 10, 10 + 4096 * tiles)

        records = [
            make(5, "math_z", 75),
            make(6, "math_z", 72),
            make(3, "math_a", 72),
            make(2, "math_a", 72),
            make(1, "math_a", 72),
            make(7, "en_x", 70),
            make(8, "en_x", 70),
            make(9, "math_other", 128),
        ]
        hosts = [
            Host(11652, 3, "math"),
            Host(11652, 2, "en"),
            Host(11651, 0, "math"),
            Host(11652, 5, "math"),
            Host(11652, 1, "en"),
            Host(11653, 1, "math"),
        ]
        args = (counts(), counts(math=4, en=2))
        plan = recompute(records, hosts, *args)
        self.assertEqual(plan, evidence(records, hosts, *args))
        self.assertEqual(plan, recompute(reversed(records), reversed(hosts), *args))
        selected = recompute([records[i] for i in (3, 4, 5, 6)], hosts, *args)
        self.assertEqual(plan["schedule_sha256"], selected["schedule_sha256"])
        self.assertEqual(plan["affected_updates"], 1)
        self.assertEqual(plan["total"]["with_partner"], 6)
        self.assertEqual(plan["total"]["placed"], 4)

    def test_one_host_per_update(self):
        records = [Tail("qa_x", i, 0, 4, 300000) for i in (0, 1)]
        seats = [Host(j, 1, "qa") for j in (11651, 11652)]
        plan = recompute(records, seats, counts(), counts(qa=2))
        self.assertEqual(plan["total"]["host_pairs"], 0)
        self.assertEqual(plan["schedule_sha256"], sha256(b"").hexdigest())
        self.assertIsNone(plan["min_target_distance"])
        for tails, hosts, baseline in (
            (records * 2, seats, counts()),
            (records, seats + [Host(11652, 1, "en")], counts()),
            (records, seats, counts(qa=1)),
            (records, seats, counts(qa=False)),
        ):
            with self.assertRaises(ValueError):
                recompute(tails, hosts, baseline, counts(qa=2, en=1))

    def test_public_baseline(self):
        ref = scan.inputs()
        prior = ref["thresholds"]["262145"]["maxima"]["assigned"]["once"]["1"][
            "by_domain"
        ]
        native = {k: r["units"] for k, r in prior.items()}
        r = recompute([], [], native, ref["quotas"])["total"]
        self.assertEqual(r["ordinary_positions"], 805306368)
        self.assertEqual(r["native_strict"], 68056)
        self.assertEqual(r["intact_strict"], r["exchanged_strict"])
