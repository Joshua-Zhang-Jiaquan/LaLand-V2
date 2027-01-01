"""Additional checks on the existing numerical protocol. No worker-global mutation."""
import sys
import traceback

from .entry import bind, require, canonical
from . import checks, settings


def precheck(device, report=None):
    import isolated_vjp

    vjp = isolated_vjp.run_cpu() if device.type == "cpu" else isolated_vjp.run(device)
    if report is not None:
        report("vjp", vjp)
    return dict(vjp=vjp, scans=settings.scans(device, report))


def witnessed(device, emit):
    from generated_device import trajectory, compare
    from training import train
    from witness_detail import compare as repeat

    history = {}

    class Inspector(trajectory.Witnesses):
        """One scratch area per worker. Compare before the original references disappear."""

        def _check(self, key, values, store, prior):
            try:
                return self._compare(key, values, store, prior)
            except Exception:
                traceback.print_exc(file=sys.stderr)
                raise

        def _compare(self, key, values, store, prior):
            info, bounds = super()._check(key, values, store, prior)
            for tag, measured in bounds.items():
                if tag == "n1":
                    event = "c1"
                elif len(prior) == 2:
                    event = "cr"
                elif store == "c2":
                    event = "c2"
                else:
                    event = "nr"
                pair = event + "_vs_" + tag
                row = history.setdefault(pair, {})
                require(pair in checks.PAIRS and key not in row, "unexpected witness")
                path, expected = self.pins[tag, key]
                observed = dict(info, reference=expected, **measured)
                record = repeat(path, (data for _, data in compare._parts(values)),
                                category=key, expected=expected, observed=observed)
                require(record.comparison == observed, "different comparator result")
                row[key] = record.public()
                if device.type == "cuda":
                    # A later allocation or aggregation failure must not erase this check.
                    log = dict(rank=self.rank, pair=pair, result=row[key])
                    print("strict-inventory " + canonical(log).decode(), flush=True)
            return info, bounds

    # The model, optimizer, capture locations and scratch lifetime are unchanged.
    run_six = bind(trajectory._run, Witnesses=Inspector)
    run = bind(trajectory.run, _run=run_six)
    result = run(device, emit=emit)
    parts = train.gather(history)
    checks.comparisons(result, parts)
    return result, parts
