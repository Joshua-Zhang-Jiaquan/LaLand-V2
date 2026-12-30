"""Synthetic crossed effects on the public FF and S anchors, without any worker imports."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from horizon_results import review as r


def _identity(parent):
    folder = Path(__file__).resolve().parents[2] / "read_horizon"
    code = {p.name: sha256(p.read_bytes()).hexdigest() for p in folder.glob("*.py")}
    run = parent["runs"]["native"]
    return dict(
        protocol="s17-crossed-read-v1",
        checkpoint="769601fffb49208a3fa4a42daceaa5499c9aa0ab5702a7f804d745e5827f8572",
        sidecar="c70d19785136c799ee87f608d0b98428bf0a36fcfbf579353b1e3c43ef5bdaa1",
        device="cpu",
        precision="bf16",
        kind="text",
        eligible_for_nomination=False,
        exploratory=True,
        split="development",
        scheduled_training=False,
        source=r.digest(code),
        parent=r.PARENT,
        parent_receipt=run["receipt"],
        parent_source=run["source_sha256"],
        spec=sha256((folder / "DESIGN.md").read_bytes()).hexdigest(),
        data="214f5ce73b76a915f2a27026cdfb9a7b8d6ad7ffa026a03a56e34c53d0095dd2",
        domains=list(r.DOMAINS),
        ordered_arms=["FF", "RF", "FR", "RR"],
        start_page=768,
        documents=256,
        batches=128,
        suffix_tokens=256,
        seed=20261230,
        draws=10000,
        max_sum_error=1e-7,
        numpy="1.26.4",
        torch="2.8.0a0+5228986c39.nv25.06",
    )


def _domain(parent, domain, k, shift):
    def anchor(n):
        return parent[n]["domains"][domain]["cells"]["lexical_neural"]["estimate"]

    ff, short = anchor("16384"), anchor("4096")
    # All 64 artificial documents within this domain have k changed blocks.
    a, b = k / 256, k / 128
    cells = dict(FF=ff, RF=ff - shift, FR=ff - a, RR=ff - shift - b, S=short)
    effects = dict(
        FF_minus_RF=shift,
        FF_minus_FR=a,
        FF_minus_RR=shift + b,
        FR_minus_RR=shift + b - a,
        RF_minus_RR=b,
        interaction=a - b,
        linear=shift + (b - a) / 2,
        lexical=(a + b) / 2,
        RR_minus_S=ff - shift - b - short,
        FF_minus_S=ff - short,
    )
    return k, cells, effects


def _point(xs, denominator=None):
    # Each draw has identical domain composition for this fixture.
    x = sum(xs) / (len(xs) if denominator is None else denominator) if xs else None
    row = dict(estimate=x, ci95=[x, x] if xs else None, valid_draws=10000 if xs else 0)
    if denominator is not None:
        row.update(
            wins=64 * sum(y > 0 for y in xs),
            losses=64 * sum(y < 0 for y in xs),
            ties=64 * sum(y == 0 for y in xs),
        )
    return row


def _group(rows):
    n = len(rows) * 64
    ks = [k for k, _, _ in rows]
    changed = sum(ks) * 64
    far = sum(k // 2 for k in ks) * 64
    both = sum(k // 3 for k in ks) * 64
    double_far = sum(k // 4 for k in ks) * 64
    counts = dict(
        changed_slots=changed + both,
        changed_blocks=changed,
        changed_documents=64 * sum(k > 0 for k in ks),
        both_slots_changed_blocks=both,
        changed_without_far_blocks=changed - far,
        far_slots=far + double_far,
        far_blocks=far,
        both_slots_far_blocks=double_far,
        far_documents=64 * sum(k >= 2 for k in ks),
        lost_far_slots=far + double_far,
        far_blocks_by_search=dict(FF=far, RF=far, FR=0, RR=0),
    )
    subsets = {}
    for label in ("affected", "unaffected"):
        active = label == "affected"
        selected = [e for k, _, e in rows if (k if active else 8 - k)]
        blocks = changed if active else 8 * n - changed
        subset = {}
        for name in r.PAGE:
            subset[name] = _point([e[name] if active else 0.0 for e in selected], blocks / 512)
        subsets[label] = dict(
            documents=len(selected) * 64, blocks=blocks, tokens=blocks * 32, contrasts=subset
        )
    return dict(
        documents=n,
        blocks=n * 8,
        tokens=n * 256,
        counts=counts,
        conditional=subsets,
        cells={k: _point([c[k] for _, c, _ in rows]) for k in rows[0][1]},
        contrasts={k: _point([e[k] for _, _, e in rows], len(rows)) for k in rows[0][2]},
    )


def _report(shift=0.125, blocks=(0, 2, 5, 8)):
    parent = json.loads((r.SCREENS / "shared-text.json").read_bytes())
    original = parent["results"]
    domains = {d: _domain(original, d, k, shift) for d, k in zip(r.DOMAINS, blocks, strict=True)}
    results = dict(
        seed=20261230,
        draws=10000,
        primary="FF_minus_RF",
        units="nats per token",
        crosscheck=dict(primary=True, decomposition=True),
        overall=_group(list(domains.values())),
        domains={d: _group([v]) for d, v in domains.items()},
    )
    return dict(
        source=_identity(parent),
        receipt="a" * 64,
        results=results,
        checks=dict(
            documents=256,
            ordered_blocks=2048,
            matched_page_pairs=4096,
            unchanged_pairs=2048 - 64 * sum(blocks),
            tokens_per_arm=65536,
            max_total_error=0.0,
            max_inactive_error=1e-7,
            parent_cost=-original["short_minus_full"]["cells"]["lexical_neural"]["estimate"],
        ),
    )


class Review(unittest.TestCase):
    def setUp(self):
        self.report = _report()

    def test_signed_primary_and_empty_groups(self):
        self.assertEqual(r.digest(self.report["source"]), r.SOURCE)
        for shift, sign in ((0.125, "benefit"), (-0.125, "harm"), (0.0, "unresolved")):
            for blocks in ((0, 2, 5, 8), (0,) * 4, (8,) * 4):
                self.assertEqual(r.verify(_report(shift, blocks)), sign)

    def test_reject_source_changes_and_nonpublic_extras(self):
        for change in (
            lambda x: x.update(receipt="a" * 63),
            lambda x: x.update(receipt=x["source"]["parent_receipt"]),
            lambda x: x["source"].update(parent_source="f" * 64),
            lambda x: x["source"].update(scheduled_training=0),
            lambda x: x["checks"].update(max_total_error=1.01e-7),
            lambda x: x["checks"].update(max_inactive_error=-0.1),
            lambda x: x["checks"].update(parent_cost=0.0),
            lambda x: x["checks"].update(unchanged_pairs=1),
            lambda x: x["checks"].update(ordered_blocks=2048.0),
            lambda x: x["results"].update(draws=9999),
            lambda x: x["results"]["crosscheck"].update(primary=1),
            lambda x: x["results"]["domains"].pop("qa"),
            lambda x: x["results"]["overall"].update(rows=[]),
        ):
            value = deepcopy(self.report)
            change(value)
            with self.assertRaises(ValueError):
                r.verify(value)
        # Exchange entire strata while preserving all pooled outcomes and counts.
        groups = self.report["results"]["domains"]
        groups["english"], groups["math"] = groups["math"], groups["english"]
        with self.assertRaises(ValueError):
            r.verify(self.report)

    def test_sparse_subset_reuses_draws_of_its_only_domain(self):
        report = _report(blocks=(1, 0, 0, 0))
        results = report["results"]
        # Concentrate the 64 changed blocks in eight fully affected documents.
        # In this invented review one draw misses all eight.
        for group in (results["overall"], results["domains"]["english"]):
            group["counts"]["changed_documents"] = 8
            yes = group["conditional"]["affected"]
            no = group["conditional"]["unaffected"]
            yes["documents"] = 8
            no["documents"] = group["documents"] - 8
            for key in r.PAGE:
                row = yes["contrasts"][key]
                row.update(
                    wins=8 if row["wins"] else 0, losses=8 if row["losses"] else 0, valid_draws=9999
                )
                no["contrasts"][key]["ties"] = no["documents"]
                group["contrasts"][key].update(
                    wins=row["wins"], losses=row["losses"], ties=no["documents"]
                )
        self.assertEqual(r.verify(report), "benefit")
        for point in results["overall"]["conditional"]["affected"]["contrasts"].values():
            point["valid_draws"] = 10000
        with self.assertRaises(ValueError):
            r.verify(report)

    def test_reject_infeasible_groups_and_marginals(self):
        for change in (
            lambda g: g["counts"].update(changed_slots=1),
            lambda g: g["counts"].update(lost_far_slots=0),
            lambda g: g["counts"]["far_blocks_by_search"].update(FR=1),
            lambda g: g["counts"].update(changed_without_far_blocks=-1),
            lambda g: g["counts"].update(far_documents=1),
            lambda g: g["counts"].update(far_slots=65, lost_far_slots=65, both_slots_far_blocks=1),
            lambda g: g["counts"].update(changed_slots=129, both_slots_changed_blocks=1),
            lambda g: g["cells"]["FR"].update(ci95=[0.1, 0.0]),
            lambda g: g["cells"]["S"].update(estimate=float("nan")),
            lambda g: g["contrasts"]["linear"].update(estimate=0.25),
            lambda g: g["contrasts"]["lexical"].update(wins=0, ties=64),
            lambda g: g["contrasts"]["interaction"].update(estimate=-0.2),
            lambda g: g["contrasts"][r.PRIMARY].update(wins=0, losses=64),
            lambda g: g["contrasts"][r.PRIMARY].update(wins=63, ties=1),
            lambda g: g["contrasts"][r.PRIMARY].update(valid_draws=9000),
            lambda g: g["contrasts"][r.PRIMARY].update(ci95=[0.1, 1000.0]),
            lambda g: g["conditional"]["unaffected"].update(documents=48),
            lambda g: g["conditional"]["unaffected"]["contrasts"]["lexical"].update(
                ci95=[0.0, 0.1]
            ),
            lambda g: g["conditional"]["affected"]["contrasts"]["interaction"].update(
                estimate=-0.1
            ),
            lambda g: g["conditional"]["affected"]["contrasts"]["lexical"].update(valid_draws=8000),
            lambda g: g["conditional"]["affected"]["contrasts"]["lexical"].update(ids=[]),
        ):
            value = deepcopy(self.report)
            change(value["results"]["domains"]["chinese"])
            with self.assertRaises(ValueError):
                r.verify(value)

    def test_only_canonical_distinct_and_pinned_files(self):
        raw = r.encode(self.report)
        pin = sha256(raw).hexdigest()
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            a, b = root / "a", root / "b"
            a.write_bytes(raw)
            b.hardlink_to(a)
            with self.assertRaises(ValueError):
                r.export(a, b, pin)
            b.unlink()
            b.write_bytes(raw + b"\n")
            with self.assertRaises(ValueError):
                r.export(a, b, pin)
            a.write_bytes(b.read_bytes())
            with self.assertRaises(ValueError):
                r.export(a, b, sha256(a.read_bytes()).hexdigest())
            a.write_bytes(raw)
            b.write_bytes(raw)
            with self.assertRaises(ValueError):
                r.export(a, b, "0" * 64)
            self.assertEqual(r.export(a, b, pin), self.report)
            out = io.TextIOWrapper(io.BytesIO())
            with (
                patch.object(sys, "argv", ["review", "--pair", str(a), str(b), "--sha256", pin]),
                redirect_stdout(out),
            ):
                r.main()
            self.assertEqual(out.buffer.getvalue(), raw)
            out.close()
            with (
                patch.object(sys, "argv", ["review"]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                r.main()
            (root / "shared-text.json").write_bytes((r.SCREENS / "shared-text.json").read_bytes())
            (root / "read-horizon.json").write_bytes(raw)
            with patch.object(r, "SCREENS", root):
                self.assertEqual(r.published(pin), self.report)
                with (
                    patch.object(sys, "argv", ["review", "--sha256", pin]),
                    redirect_stdout(io.StringIO()) as status,
                ):
                    r.main()
                self.assertEqual(
                    status.getvalue().splitlines(),
                    ["S17 read-horizon aggregates verified, primary benefit"],
                )
                with self.assertRaises(ValueError):
                    r.published("e" * 64)
                (root / "shared-text.json").write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    r.published(pin)
