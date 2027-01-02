from types import SimpleNamespace as NS
import unittest
import numpy as np

from semantic_crop import assemble, memory, group_mass, inputs, evidence, build


def fixture():
    vocab = np.arange(80, dtype=np.int32) * 3
    o = np.arange(16384, dtype=np.int32) % 80
    o[12288:] = 13 + np.arange(4096, dtype=np.int32) % 20
    p = np.full((256, 80), 1./160.)
    head = np.arange(62, dtype=np.int32)
    ids = np.tile(head, (256, 1))
    parent = dict(x=vocab[o], ordinal=o, parent=p, escape=np.ones(256),
                  gold=np.full(256, .005), r=dict(words=vocab, high=np.zeros(256),
                                                entropy=np.ones(256)))
    return parent, np.zeros((4096, 640), dtype=np.float32), ids


class TestCrop(unittest.TestCase):
    def test_shapes_and_accounting(self):
        self.assertEqual(memory(4096)["bf16"], 5 << 20)
        self.assertEqual(memory(16384)["earlier_bf16"], 15 << 20)
        self.assertEqual(memory(4096)["earlier_ids"], 48 << 10)
        self.assertEqual(memory(16384)["similarity_macs"], 4*memory(4096)["similarity_macs"])
        short = np.zeros((4096, 640), np.uint16)
        short[0, 0] = 0x3f80
        self.assertEqual(assemble(short)[0, 0], 1.)
        with self.assertRaises(ValueError):
            assemble(short, rotate=True)
        short[0, 0] = 0x7f80
        with self.assertRaises(ValueError):
            assemble(short)
        with self.assertRaises(ValueError):
            memory(8192)

    def test_sparse_grouping(self):
        p, h, ids = fixture()
        crop = inputs(p, h)
        q = np.full((256, 20), .05)
        lifted = crop.lift(q)
        a = group_mass(lifted, ids)
        np.testing.assert_equal(a[:, :14], 0.)
        np.testing.assert_allclose(a[:, 14:34], .05)
        np.testing.assert_allclose(a[:, 34:], 0., atol=2.e-15)
        ids[:, 14:16] = -1
        np.testing.assert_allclose(group_mass(lifted, ids)[:, -1], .1)
        p["x"][0] += 1
        with self.assertRaises(ValueError):
            inputs(p, h)

    def test_lexical_global_and_local_semantics(self):
        p, h, ids = fixture()
        calls = []
        def calculate(latent, normal, inside, raw, words, o, sim, active, j, rows, style):
            self.assertEqual(sim.shape, (32, 4096))
            self.assertEqual(len(words), 80)
            np.testing.assert_equal(o, p["ordinal"][-4096:])
            np.testing.assert_equal(active, ids[j-3840:j-3840+len(rows)])
            calls.append((j, style))
            return np.full((32, 64, 1), 5, np.int8), ["test"]
        def diversity(o, selected):
            self.assertEqual(len(o), 16384)
            np.testing.assert_equal(o, p["ordinal"])
            np.testing.assert_equal(selected, ids)
            return np.ones(1), ["example"]
        t = NS(op=NS(STYLES=("nearest", "recent"), calculate=calculate,
                     shortlist=lambda a, s: a[:, 0]),
               diversity=NS(extract=diversity),
               cc=NS(keys=lambda a, _: a[:, :1].copy()),
               pack=NS(prescriptions=lambda *_: {"x": ("other", "abc")}))
        _, res = evidence(t, p, h, ids, "val", None, (np.zeros((640, 1)), None, None, None))
        self.assertEqual(calls, [(j, "nearest") for j in range(3840, 4096, 32)])
        np.testing.assert_equal(res["nearest"], 5)

    def test_lift_before_selection(self):
        p, h, ids = fixture()
        def address(hidden, words, o, n, matrices):
            np.testing.assert_equal(o, np.arange(len(o)) % 20)
            np.testing.assert_equal(words, p["r"]["words"][13:33])
            return dict(dot=np.zeros((258, 4096), np.float32))
        def mass(scores, o, v, method, beta):
            self.assertEqual((scores.shape, v, len(o)), ((256, 4096), 20, 4096))
            return np.full((256, v), 1./v), np.zeros((256, 6))
        def components(parent, dist, amount):
            self.assertEqual(dist.shape, (256, 80))
            np.testing.assert_equal(dist[:, :13], 0.)
            ref = group_mass(dist, ids)
            return ids, dict(cache=ref, p=ref), NS(assess=lambda _: dict(cost=np.ones(256)))
        def history(logit, o, v, beta, cols):
            self.assertEqual(v, 20)
            np.testing.assert_equal(cols[:, :13], -1)
            np.testing.assert_equal(cols[:, 13:33], np.tile(np.arange(20), (256, 1)))
            q = group_mass(np.full((256, v), 1./v), cols)
            return np.zeros((256, 64, 12)), q
        pt = NS(components=components, history=history, describe=lambda *a: (1, 2),
                assign=lambda a, b: 0)
        t = NS(address=address, cc=NS(mass=mass), rf=NS(pt=pt, extra=lambda q, *a: q,
               label=lambda a, b: np.zeros(256)),
               addr=NS(profile=lambda k: k, logits=lambda s, k: s["dot"][2:]),
               best=lambda *a: (None, np.ones(256)))
        row, columns, _, dense = build(t, p, h, ["ratio"], None)
        np.testing.assert_equal(columns, ids)
        np.testing.assert_allclose(row["ratio"], group_mass(dense["ratio"], ids), atol=2.e-15, rtol=0.)
        np.testing.assert_equal(dense["ratio"], dense["dot"])
