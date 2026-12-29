"""Independent observation of generated trajectories and live selected banks."""

from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
from weakref import WeakValueDictionary

import torch
from confirmation_training.binding import bind
from controls import Control, preset
from resident_cache.audit import Live, _Observe, _pass
from resident_cache.review import read, SNAPSHOT
from resident_cache.storage import require

from .reader import History, Staged


class HistoryTrace(Live):
    def __init__(self, meter):
        super().__init__()
        self.meter = meter
        self.traffic = []
        self.banks = WeakValueDictionary()
        self.peak = 0
        self.combined = 0

    def _history(self, x):
        if not isinstance(x, History):
            return x
        if x.bank is not None:
            for t in (x.bank.data, x.bank.ids):
                self.banks[id(t)] = t
        return x.payload

    def observe(self, hidden, state):
        layers = tuple(
            s._replace(keys=self._history(s.keys), values=self._history(s.values))
            for s in state.layers
        )
        super().observe(hidden, state._replace(layers=layers))
        self.traffic.append(self.meter["old_bytes"])
        charge = {
            x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
            for x in self.banks.values()
        }
        self.peak = max(self.peak, sum(charge.values()))
        self.combined = max(self.combined, self.points[-1][1] + sum(charge.values()))


class Record(_Observe):
    def __init__(self, inner):
        super().__init__(inner)
        self.trace = HistoryTrace(inner.meter)


@torch.no_grad()
def experiment(row, external):
    n, b, c, served = row["span"], row["batch"], row["cut"], row["served"]
    cfg = preset("tiny", row["family"], layers=2, d_model=16, n_heads=2, kv_heads=2, ffn=32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7719)
        net = Control(cfg).eval()
        ids = torch.randint(cfg.text_vocab, (b, n))
    m = Staged(net, capacity=n, external=external)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        trace = bind(_pass, _Observe=Record)(m, ids, c, served)
    require(trace.digest.hexdigest() == row["trajectory"], "unexpected trajectory")
    require(
        max(x[1] for x in trace.points) == row["resident_peak"]
        and len(trace.points) == row["calls"],
        "cache history changed",
    )
    require(m.counts == row["counts"], "unexpected writes")
    writes = b * n * 64 * external
    stages = 8 if served else 0
    # Per K or V across rows and external layers, including padding and repetitions.
    slots = b * 2 * external * 3
    slot_bytes = 16 * 2 * 8 * 2
    q = m.meter
    require(q["history_write_bytes"] == writes, "incomplete history")
    require(
        q["reused_slots"] == 31 * stages * slots
        and q["reused_bytes"] == 31 * stages * slots * slot_bytes,
        "missed reuse",
    )
    require(
        q["bank_bytes"] == stages * slots * slot_bytes and q["bank_id_bytes"] == stages * slots * 8,
        "bank copy",
    )
    require(q["old_slots"] + q["new_slots"] + q["padded_slots"] == slots * n // 32, "coverage")
    require(
        q["old_bytes"] == q["old_slots"] * slot_bytes
        and q["new_bytes"] == q["new_slots"] * slot_bytes,
        "payload",
    )
    p = n - 256 if served else n
    limit = (b * 2 * external) * (2 * ((p - c) // 32) + (p - 1) // c + 3 * stages)
    require(q["old_slots"] <= limit, "old page bound")
    require(trace.peak == (slots * (slot_bytes + 8) if served else 0), "retained bank size")
    require(trace.combined == row["resident_peak"] + trace.peak, "live snapshots")
    prompt_bytes = trace.traffic[-257 if served else -1]
    decode_bytes = q["old_bytes"] - prompt_bytes
    require(q["reused_valid_slots"] * slot_bytes == 31 * decode_bytes, "repeated reads")
    comparison = q
    if served:
        control = Staged(net, capacity=n, external=external, reuse=False)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            baseline = bind(_pass, _Observe=Record)(control, ids, c, served)
        require(
            baseline.digest.digest() == trace.digest.digest() and baseline.points == trace.points,
            "baseline drift",
        )
        require(
            baseline.peak == 0 and baseline.traffic[:-256] == trace.traffic[:-256], "baseline state"
        )
        comparison = control.meter
        require(
            control.counts == m.counts
            and comparison["bank_bytes"] == 0
            and comparison["reused_bytes"] == 0,
            "unintended reuse",
        )
        require(
            comparison["old_bytes"] == prompt_bytes + 32 * decode_bytes
            and comparison["new_bytes"] == q["new_bytes"],
            "baseline payload",
        )
        require(comparison["history_write_bytes"] == writes, "baseline history")
        # Every block consumes the very same addresses thirty-two times.
        for i in range(8):
            chunk = baseline.traffic[-257 + 32 * i :][:33]
            each = trace.traffic[-256 + 32 * i] - trace.traffic[-257 + 32 * i]
            require(
                all(x - y == each for x, y in zip(chunk[1:], chunk[:-1], strict=True)),
                "baseline per-token reads",
            )
    return dict(
        family=cfg.family,
        span=n,
        served=served,
        batch=b,
        external=external,
        trajectory=row["trajectory"],
        history_peak=row["resident_peak"],
        bank_peak=trace.peak,
        combined_peak=trace.combined,
        meter=dict(q),
        old_slot_limit=limit,
        old_bytes_without_reuse=comparison["old_bytes"],
        prompt_old_bytes=prompt_bytes,
        decode_old_bytes=decode_bytes,
        decode_old_bytes_without_reuse=comparison["old_bytes"] - prompt_bytes,
    )


def run():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and torch.get_num_threads() == 1
        and not torch.cuda.is_initialized(),
        "single CPU thread only",
    )
    read()
    basis = json.loads(SNAPSHOT.read_bytes())
    require(basis["torch"] == str(torch.__version__), "same framework required")
    rows = [experiment(row, x) for row in basis["rows"] if row["family"] != "dense" for x in (1, 2)]
    return dict(
        rows=rows,
        synthetic=True,
        device="cpu",
        approved=False,
        torch=basis["torch"],
        reference=sha256(SNAPSHOT.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--out", type=Path, required=True)
    f = cli.parse_args().out
    require(f.is_absolute() and not f.exists() and not f.is_symlink(), "new absolute output only")
    result = run()
    with f.open("x") as out:
        json.dump(result, out, sort_keys=True, allow_nan=False, indent=2)
        out.write("\n")
