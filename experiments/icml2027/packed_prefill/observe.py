"""Measure four explicit destinations on generated CPU prompts. No counter reads builder totals."""

from collections import Counter
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from architecture import archive, build_model, lexical, memory, preset
from data import check

from . import prefill
from .reader import _Builder


class Destinations(TorchDispatchMode):
    """Attribute ATen operations to their immediate Python implementation.

    Check the owner, shape and dtype together. An operation introduced elsewhere
    should not appear as one of the four measured sites.
    """

    def __init__(self, cfg, batch):
        super().__init__()
        self.cfg = cfg
        self.batch = batch
        self.count = Counter()
        self.payload = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        value = func(*args, **(kwargs or {}))
        op = func._schema.name
        if (
            op not in ("aten::cat", "aten::clone", "aten::copy_")
            or not torch.is_tensor(value)
            or not value.numel()
        ):
            return value
        site = sys._getframe(1).f_code
        shape = tuple(value.shape)
        if not shape or shape[0] != self.batch:
            return value
        c = self.cfg
        pages = (
            len(shape) == 5
            and shape[2:] == (c.kv_heads, 16, c.dh)
            and value.dtype in (torch.bfloat16, torch.float32)
        ) or (len(shape) == 3 and shape[2:] == (16,) and value.dtype == torch.int32)
        if op == "aten::cat" and pages and site is archive.Pages.append.__code__:
            key = "archive_cat"
        elif op == "aten::copy_" and pages and site is _Builder._append.__code__:
            key = "archive_copy"
        elif (
            op == "aten::clone"
            and site is lexical._append.__code__
            and shape == (self.batch, 1 << 19, 3)
            and value.dtype == torch.int32
        ):
            key = "index_clone"
        elif (
            op == "aten::cat"
            and site is memory.scan.__code__
            and shape[2:] == (c.kv_heads, 2 * c.dh, c.dh + 1)
            and value.dtype == torch.float32
        ):
            key = "old_cat"
        else:
            return value
        self.count[key] += 1
        self.payload[key] += value.numel() * value.element_size()
        return value


def archive_size(state):
    # Deduplicate underlying storage across K, V and raw ID history.
    stores = {}
    for pages in (state.keys, state.values, state.copy_ids):
        for x in pages.chunks:
            st = x.untyped_storage()
            stores[st.data_ptr()] = st.nbytes()
    return sum(stores.values())


def fingerprint(state):
    h = sha256()

    def visit(v):
        if isinstance(v, torch.Tensor):
            check(not v.requires_grad and not v.is_cuda, "CPU inference tensors only")
            if v.is_floating_point():
                check(torch.isfinite(v).all().item(), "nonfinite carry")
            h.update(str((v.dtype, tuple(v.shape))).encode())
            # Empty routing columns have no payload and may use a zero stride.
            if v.numel():
                h.update(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(v, tuple):
            h.update(str((type(v).__name__, len(v))).encode())
            for field in v:
                visit(field)
        else:
            check(v is None or type(v) is int, "unexpected carry field")
            h.update(repr(v).encode())

    visit(state)
    return h.hexdigest()


@torch.no_grad()
def one(batch, n, bf16, *, single="copy"):
    check((batch, n) in CASES and type(bf16) is bool, "unregistered generated geometry")
    cfg = preset("tiny", max_seq=16384, retrieval="lexical", supervision="none", copy_dim=64)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(61563)
        m = build_model(cfg).eval()
        x = torch.randint(cfg.text_vocab, (batch, n))
    a, b = Destinations(cfg, batch), Destinations(cfg, batch)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        with a:
            native = m.commit(x, seeds=42)
        h = fingerprint(native)
        reference = archive_size(native)
        del native
        with b:
            candidate, counts = prefill(m, x, seeds=42, single=single)
        check(fingerprint(candidate) == h, "carry mismatch")
    observed = dict(
        native_archive_cat_bytes=a.payload["archive_cat"],
        packed_archive_copy_bytes=b.payload["archive_copy"],
        native_index_clone_bytes=a.payload["index_clone"],
        packed_index_clone_bytes=b.payload["index_clone"],
        omitted_old_cat_bytes=a.payload["old_cat"] - b.payload["old_cat"],
        net_copy_bytes_saved=sum(a.payload.values()) - sum(b.payload.values()),
    )
    check(not a.payload["archive_copy"] and set(b.payload) <= {"archive_copy"}, "unexpected target")
    check(
        all(counts[k] == v for k, v in observed.items()),
        f"incorrect forecast {observed} versus {counts}",
    )
    physical = archive_size(candidate)
    check(
        physical == (reference if single == "native" else counts["archive_bytes"]),
        "unexpected retained storage",
    )
    return dict(
        **(
            {}
            if single == "copy"
            else dict(single=single, native_backing=reference, packed_backing=physical)
        ),
        batch=batch,
        span=n,
        bf16=bf16,
        state=h,
        native_ops=dict(a.count),
        packed_ops=dict(b.count),
        observed=observed,
    )


CASES = (
    (1, 32),
    (1, 4096),
    (1, 4128),
    (1, 8192),
    (1, 8256),
    (1, 12288),
    (1, 16128),
    (1, 16384),
    (2, 8256),
    (8, 4128),
)


def run():
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized()
        and torch.get_num_threads() == 1,
        "single CPU thread required",
    )
    return dict(
        device="cpu",
        synthetic=True,
        approved=False,
        torch=str(torch.__version__),
        rows=[one(b, n, bf16) for b, n in CASES for bf16 in (False, True)],
    )


def singletons():
    """Reproduce the original readout, then vary only final single-piece storage."""
    path = Path(__file__).with_name("operations.json")
    blob = path.read_bytes()
    digest = sha256(blob).hexdigest()
    check(
        digest == "1c6346193bf6a75aa950d2600c9f78a42676795ab9785185fc1020f04e377637",
        "original receipt",
    )
    receipt = run()
    check(receipt == json.loads(blob), "reference comparison changed")
    out = []
    for row in receipt["rows"]:
        b, n, bf16 = row["batch"], row["span"], row["bf16"]
        original = row["observed"]
        direct = {}
        for policy in ("compact", "native"):
            record = one(b, n, bf16, single=policy)
            check(
                record["state"] == row["state"] and record["native_ops"] == row["native_ops"],
                "native trajectory",
            )
            change = record["observed"]
            check(
                all(
                    change[k] == v
                    for k, v in original.items()
                    if k not in ("packed_archive_copy_bytes", "net_copy_bytes_saved")
                ),
                "changed intervention",
            )
            direct[policy] = record
        a, v = direct["compact"], direct["native"]
        check(
            a["native_backing"]
            == v["native_backing"]
            == v["packed_backing"]
            >= a["packed_backing"],
            "physical size",
        )
        check(
            v["observed"]["net_copy_bytes_saved"]
            >= a["observed"]["net_copy_bytes_saved"]
            >= original["net_copy_bytes_saved"],
            "extra writes",
        )
        check(v["observed"]["net_copy_bytes_saved"] > 0, "retaining native singletons hurt traffic")
        out.append(
            dict(
                batch=b,
                span=n,
                bf16=bf16,
                state=row["state"],
                native_storage=v["native_backing"],
                compact_storage=a["packed_backing"],
                copy_savings=original["net_copy_bytes_saved"],
                compact_savings=a["observed"]["net_copy_bytes_saved"],
                native_savings=v["observed"]["net_copy_bytes_saved"],
                compact_copy_ops=a["packed_ops"].get("archive_copy", 0),
                native_copy_ops=v["packed_ops"].get("archive_copy", 0),
            )
        )
    return dict(receipt, reference=digest, rows=out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--singletons", action="store_true")
    args = cli.parse_args()
    path = args.out
    check(path.is_absolute() and not path.exists() and not path.is_symlink(), "fresh absolute path")
    result = singletons() if args.singletons else run()
    with path.open("x") as file:
        json.dump(result, file, sort_keys=True, allow_nan=False, indent=2)
        file.write("\n")
