"""Authenticate the F2 development endpoint and replay its two native neural crops."""

from pathlib import Path

import numpy as np
import torch

from architecture import archive, lexical
import boundary_snapshot as snapshots
import scope_pages
from cycle_four import model
from distant_sums import custody
from donor_65 import members, score
from donor_65.members import read, require, sha
from evaluation import development as dev
from fixed_131.__main__ import validate_pair
from iterative.reader import feedback_enabled
from matched_remote import observation
from remote_endpoint.eligibility import reconcile
from source_262 import eligibility
from window_gain import cases, digest
from within_width.analysis import _load, _validate_scores

DESIGN = "d12b00036f824dd41fe51546573ba9b1503230c581d99808dc55f5d9e6803a79"
COVERAGE = "54704a1a5316e1926acee2998e79fa137b757efe151f732b710dde34f99a27db"
STEP, LONG, EXTRA, SHORT, TARGETS = 11650, 262144, 131072, 4096, 256
SIZE = "200m"


def _bound(proof, public, boundary, chain):
    identity, side = proof["identity"], public["sidecars"]
    pin = identity["checkpoint"]
    custody.validate(identity, pin, LONG)
    require(
        identity["arm"] == "F2"
        and identity["cycle"] == 4
        and identity["step"] == STEP
        and identity["source"] == snapshots.SOURCE
        and identity["release"] == snapshots.RELEASE
        and public["checkpoint"] == pin
        and public["reported_gate"] is True
        and public["previous"] == 11514
        and public["width"] == LONG
        and snapshots.pin(proof["evidence"])
        and len(proof["decisions"]) == 5
        and proof["decisions"][-1] == chain
        and proof["boundary"] == boundary
        and proof["registration"] == eligibility.window.TICKET
        and set(side) == {"previous", "current", "development", "extra", "profile", "replay"},
        "changed training evidence",
    )
    hashes = [pin, boundary, *proof["decisions"], *side.values()]
    require(
        all(map(snapshots.pin, hashes)) and len(set(hashes)) == len(hashes),
        "missing or crossed commitments",
    )
    return pin


def _records(root, boundary, chain):
    folder = root / "results" / "iterative-v4-f2-s42"
    for p in (folder, root / "locks/iterative-v4"):
        require(p.resolve(strict=True) == p.absolute(), "redirected training results")
    # Replay all five stage decisions for this reader, ending at the 262K gate.
    proof = eligibility.admit(root, "F2", STEP, boundary, chain)
    public, _ = _load(snapshots.HERE / "evidence" / "F2-11650.json", boundary)
    pin = _bound(proof, public, boundary, chain)
    side = public["sidecars"]
    require(sha(folder / "step-011514.json") == side["previous"], "changed previous sidecar")
    size = snapshots.verify_payload(folder / "step-011650.pt", pin)
    require(type(public["bytes"]) is int and size == public["bytes"], "wrong checkpoint size")
    primary, _ = _load(folder / "dev-11650.json", side["development"])
    extra, _ = _load(folder / "gate-131072-11650.json", side["extra"])
    _validate_scores(primary, public)
    validate_pair(primary, extra, LONG)
    header = dict(
        version="short-reader-262-neural-v1",
        design=DESIGN,
        split="development",
        checkpoint=pin,
        identity=proof["identity"],
        boundary=boundary,
        chain=chain,
        decisions=proof["decisions"],
        registration=proof["registration"],
        evidence=proof["evidence"],
        primary=side["development"],
        extra=side["extra"],
        release=members.RELEASE,
        coverage=COVERAGE,
        reader=custody.implementation(4),
        precision="cpu-bf16",
        code=digest(
            [
                sha(Path(p))
                for p in (
                    __file__,
                    eligibility.__file__,
                    eligibility.gates.__file__,
                    eligibility.window.__file__,
                    snapshots.__file__,
                    dev.__file__,
                    members.__file__,
                    score.__file__,
                    observation.__file__,
                    scope_pages.__file__,
                    archive.__file__,
                    lexical.__file__,
                    score.intervention.__file__,
                    score.addresses.__code__.co_filename,
                    validate_pair.__code__.co_filename,
                    reconcile.__code__.co_filename,
                    _validate_scores.__code__.co_filename,
                )
            ]
        ),
    )
    return header, primary["constructed"], extra["constructed"]


def _rows(packet, groups, lengths, primary, extra):
    panels = [cases(rows, "constructed", n) for rows, n in ((primary, LONG), (extra, EXTRA))]
    require(
        groups == dev.language_indices(packet.rows)
        and packet.x.dtype == np.dtype("<u4")
        and packet.x.shape == (40, members.TOTAL),
        "changed development inventory",
    )
    docs, anchors = [], []
    for i, idx in enumerate(groups[0] + groups[1]):
        # Only the registered suffix of each constructed development row enters the reader.
        raw = packet.x[idx, -LONG:].tobytes()
        ids = np.frombuffer(raw, dtype="<u4")
        require(ids.shape == (LONG,) and ids.max() < 248070, "invalid development IDs")
        reconcile(primary[i], ids, LONG, lengths)
        reconcile(extra[i], ids, EXTRA, lengths)
        values = [primary[i][length]["nll"] for length in ("short", "long")]
        require(
            all(type(x) in (float, int) and np.isfinite(x) and x >= 0 for x in values),
            "bad primary anchor",
        )
        docs.append(raw)
        anchors.append(values)
    return panels, docs, np.asarray(anchors, dtype=np.float64)


def inputs(root, pilot, boundary, chain):
    """Return a case-free proof, private immutable histories and the primary GPU anchors."""
    require(
        sha(Path(__file__).with_name("DESIGN.md")) == DESIGN
        and snapshots.pin(boundary)
        and snapshots.pin(chain)
        and boundary != chain,
        "expected registered design and independent receipts",
    )
    header, primary, extra = _records(root, boundary, chain)
    path = pilot / "long-dev"
    tokenizer = pilot.parent / "hl-next16/raw/tokenizer.json"
    require(
        path.resolve(strict=True) == path.absolute()
        and not (path / "tokens.u32").is_symlink()
        and tokenizer.resolve(strict=True) == tokenizer.absolute()
        and sha(tokenizer) == dev.TOKENIZER,
        "redirected development input or tokenizer drift",
    )
    meta, rows, groups, _ = members.inventory(pilot)
    require(
        members.summary(pilot) == read(Path(members.__file__).with_name("coverage.json"), COVERAGE),
        "unexpected development membership",
    )
    packet = dev.Bundle(path)
    require(packet.info == meta and packet.rows == rows, "development packet changed during load")
    panels, docs, anchors = _rows(packet, groups, dev.byte_lengths(tokenizer), primary, extra)
    return dict(header, constructed=panels[0], probe_constructed=panels[1]), docs, anchors


def _ordered(short, vocab):
    """Independent one-chunk lexical reference for the eight audit queries. No neural calls."""
    pages = short.reshape(1, -1, 16).int()
    ranked, _ = lexical.lookup(
        pages,
        torch.arange(0, pages.size(1), 2),
        0,
        None,
        archive.Pages((pages,)),
        1,
        text_vocab=vocab,
    )
    return ranked[:, -(TARGETS // 32) :, :2].clone()


def measure(net, ids, *, audit):
    """Native pointer-on CE under the caller's CPU inference and uncached BF16 contexts."""
    require(
        type(audit) is bool
        and type(ids) is np.ndarray
        and ids.shape == (LONG,)
        and ids.dtype == np.dtype("<u4")
        and torch.get_num_threads() == 1
        and torch.is_inference_mode_enabled()
        and torch.is_autocast_enabled("cpu")
        and torch.get_autocast_dtype("cpu") == torch.bfloat16
        and not torch.is_autocast_cache_enabled(),
        "expected a raw recipient and CPU BF16 inference",
    )
    require(
        type(net) is model.previous.Model
        and net.cfg == model.preset("F2", SIZE)
        and type(net.refiner) is model.ResidualReader
        and net.refiner.cfg == net.cfg
        and type(net.copy_head) is model.previous.AlignedHead
        and len(net.encoder) == 1
        and net.encoder[0].window == 256
        and feedback_enabled.get()
        and not any(x.training for x in net.modules())
        and net.bos.device.type == "cpu"
        and ids.max() < net.cfg.text_vocab,
        "expected the frozen two-read F2 and valid text IDs",
    )
    x = torch.from_numpy(ids.astype(np.int64))[None]
    local = _ordered(x[:, -SHORT:], net.cfg.text_vocab) if audit else None
    result = []
    for n in (SHORT, LONG):
        view = x[:, -n:]
        prefix = net.commit(view[:, :-TARGETS])
        if audit:
            # The last argument enables both logit fingerprints and the changed-label rerun.
            # The translated pair is a check on the diagnostic ranking, never a forced read.
            _, losses, _ = observation._primary(
                net, view, prefix, n - SHORT, local + (n - SHORT) // 16, True
            )
        else:
            _, losses, _ = score.read(net, view, prefix)
        del prefix
        result.append(losses[0].numpy())
    values = np.stack(result)
    require(
        values.dtype == np.float32
        and values.shape == (2, TARGETS)
        and np.isfinite(values).all()
        and (values >= 0).all(),
        "invalid live pointer loss",
    )
    return values
