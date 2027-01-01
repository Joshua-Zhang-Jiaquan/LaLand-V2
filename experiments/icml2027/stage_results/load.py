"""Small, read-only development stage loader.

stage(step, PINS[step]) returns NLL in nats per target. Only nll16 uses ordinary
texts (256 documents). nll4 and nllfull use the same 40 packed histories. The
penalty is packed full minus 4K, with paired 95% limits. Counts are out of 40
injected probes. revised means latest after revision, removed means still exact
after removal. Optimizer time is cumulative aggregate H100 hours. bpb uses 16
shared 4K texts and the native policy in bits per UTF-8 target byte. cost is
100 * (one-read minus two-read) / one-read on ordinary 16K NLL at the smaller
optimizer budget, with paired 95% limits. None denotes an unavailable match.
"""

from math import fsum, isfinite
from pathlib import Path

import boundary_snapshot as b
from boundary_snapshot.report import verify as verify_boundary
from gate_margins.table import TICKET, link
from shared_stages import curve


BASE = Path(__file__).resolve().parents[1]
ARMS = ("F1", "F2", "H1", "H2")
LANG = ("english", "chinese")
OLD = "shared_overlay/paired-9728.json"
ORDINARY = "0ba7384a55db25492083cab59fee4d602cb1850cde54abe528c53f8491a6500e"
TARGETS = {
    "ordinary": "c07a87508e1f087aa8f99b40b64abd008b640702fe824722486cd60d02f6bfdd",
    "constructed": "439f212bcfa188be0602cf5bd62a34065b7f0975cf9f603b54fdc57e69dfe392",
}
GRIDS = {
    11394: (10882, 11002, 11008, 11136, 11264, 11392, 11394),
    11650: (11394, 11514, 11520, 11648, 11650),
    11778: (11650, 11770, 11778),
}


def need(condition):
    if not condition:
        raise ValueError("inconsistent milestone evidence")


def paths(step):
    """Relative archive keys. A new milestone requires an external digest map."""
    need(type(step) is int and step in curve.ORDER)
    return (
        f"window_gain/evidence/windows-{step}.json",
        f"shared_stages/evidence/all-{step}.json",
        OLD,
        *(f"boundary_snapshot/evidence/{a}-{step}.json" for a in ARMS),
        *(
            f"gate_margins/evidence/{a}-{n}.json"
            for n in curve.ORDER
            if n <= step
            for a in ARMS
        ),
        *((f"terminal_cost/evidence/step-{step}.json",) if step in GRIDS else ()),
    )


# Independently retained archive digests for the four completed stages.
_ARCHIVE = {
    "boundary_snapshot/evidence/F1-10882.json": "12460fb7f06d0780ff9be8c14990ca9dff1f16ea3f83c2cb16fb2d36e8479d8c",
    "boundary_snapshot/evidence/F1-11394.json": "d3a2ee93436ec390ea415bbd02f22b8f9b8cf77bee0f17934768af2248fed522",
    "boundary_snapshot/evidence/F1-11650.json": "80638546077e02cbd4b681636d75250d03f12bac88c60522ae065aed1477c5dc",
    "boundary_snapshot/evidence/F1-11778.json": "39fd18e04d3bfdf2df6f03906870bb344b1a6e26e670814eab632c6007f1f8c0",
    "boundary_snapshot/evidence/F2-10882.json": "e76c64c4dbc1832f64c345353fbf61b9f9f5174575906b614906b199862b2b01",
    "boundary_snapshot/evidence/F2-11394.json": "fe1771534cf94e7030c0ba689aabf164f032f64ac141c31b52cd8e2673f95ae2",
    "boundary_snapshot/evidence/F2-11650.json": "52421238a8b26aaef92d60b05bcb4845a1b5ec27eeacf219faeadd31c4c11f9d",
    "boundary_snapshot/evidence/F2-11778.json": "e3b64b76268eebe4867c5109e8d5212e091ad61f9071829bb5876db4a9c54623",
    "boundary_snapshot/evidence/H1-10882.json": "e4bcc8a775165a6b3f64e6ae11e61b20caebe5484940f3b1af5c163a93857811",
    "boundary_snapshot/evidence/H1-11394.json": "104b2e9bac9c45a0a9b41184ec0c9b18c6f1627e36e1df7f3b4784a7dbd19eab",
    "boundary_snapshot/evidence/H1-11650.json": "30726d43cef2328dacafec34f6009544b7f9e606f6a8883e0a32f27a72fed3dd",
    "boundary_snapshot/evidence/H1-11778.json": "4c8e4de40f5c8f0fe56308d34d53b178aaaa7f3866aeacfd7a2e6f728fd67c36",
    "boundary_snapshot/evidence/H2-10882.json": "882f938e9cf2def7603f88e1720a031dcdc19c085b8936b8b0a6088ea94de92c",
    "boundary_snapshot/evidence/H2-11394.json": "d5ff756c33077eb042a2a66475043ee97bac806fc7e0276b2285cb9fef1bac00",
    "boundary_snapshot/evidence/H2-11650.json": "8c112d05d0141087bb413e3c7245475daf53b391a576e478c5321116c50b0af0",
    "boundary_snapshot/evidence/H2-11778.json": "bdbf75c5f50e64b63b8ddc425f38e38d9ff414ebea8e79e20aabae449ccb7db5",
    "gate_margins/evidence/F1-10882.json": "b43992720b0c8bd6cffed1c2c4175bf47949d31380f2d74029dbe9fb1c454ee1",
    "gate_margins/evidence/F1-11394.json": "1e035f7923ce0d513707ab89f3ce26a93e23769557ca8447cf59991d74a47f40",
    "gate_margins/evidence/F1-11650.json": "0616203d18e387625402a454cb5f16e196f153e0f163702f124cebbdb0396ada",
    "gate_margins/evidence/F1-11778.json": "09246ccf768a1b077487b37625cc50ffbe9d7af51e5d5db09dc878dd18f6ac34",
    "gate_margins/evidence/F2-10882.json": "68f06df832539d9f59dbca2ef6113ad25d39587c8eb1e892fd5beb620e592363",
    "gate_margins/evidence/F2-11394.json": "fbecb394f25bb24f3d971a1c28cc5a866e10d33320c588ee531043367f2a327e",
    "gate_margins/evidence/F2-11650.json": "306bf26db505c662f7b4fa0b4ca58840423095072e54d3feb6a49d0fd073afd6",
    "gate_margins/evidence/F2-11778.json": "d4a11996e52396b04a0023437b39089a8611224a3acd12c5f34f29b3df34e0ff",
    "gate_margins/evidence/H1-10882.json": "87edab69fc13116543a5ab38c82c3f651c6a143ad77ad7839d21fa654afe0148",
    "gate_margins/evidence/H1-11394.json": "5ea2a1dcb8d93fd4523b4d9e2ba10b0a16479d7941af58c0ef7540e00226e45b",
    "gate_margins/evidence/H1-11650.json": "d5b8a63740c912246e008628996193f94b46d527f6f02a32b06db9bf19847126",
    "gate_margins/evidence/H1-11778.json": "1001d9c463521bed054bf775710607f5a321e0ce11df826fde5e0eeb1208764c",
    "gate_margins/evidence/H2-10882.json": "624b8ec5245f57a40898827bfcbc800698f88f4f426eded7cb8b231ebfc15753",
    "gate_margins/evidence/H2-11394.json": "3a45006099e40cb9b289c17b758f4b09acd7462a6fa9c1b534c03ddc2a1253eb",
    "gate_margins/evidence/H2-11650.json": "855d88d9329d1282cd7e4c3b2a9457de808b20bbf299ae545b0c8129ca769f44",
    "gate_margins/evidence/H2-11778.json": "ccdfa489916daaa827440d0c807c76979e745abdb719a5ec30857db09ad14890",
    "shared_overlay/paired-9728.json": "788641dff7071ea8d72aa85ad76437de9ea5bfb0f3c953bc68287b7177a998da",
    "shared_stages/evidence/all-10882.json": "cf328d3dcac04e01068e0106b0ce5d236ad5fce3170092a1313cb0b7b62f40f1",
    "shared_stages/evidence/all-11394.json": "27942ffe1dc242d74af05c2a193329386726150268798498e9bf8e8fb47d2682",
    "shared_stages/evidence/all-11650.json": "cb6425304f783cdd62149ac5310db6a812e5a6a29fd5cc3fb1b07fe4020594ba",
    "shared_stages/evidence/all-11778.json": "1eaeb09b2c068bca45969dbf35ac027b2365cfa9815f042bdcce620632c18e6e",
    "terminal_cost/evidence/step-11394.json": "a26f269ec17099d23b0137fd8dc4ec070ac3e9313d1c6885620a84c7972620fd",
    "terminal_cost/evidence/step-11650.json": "b00ac456e46e5f2e9e80584d6c33e00ae88d8f92d8bb1c77a1b01b24988887c7",
    "terminal_cost/evidence/step-11778.json": "4b2dee3a03d7a5bf67db520420d0e8efaa2403ab298c1415510a5a2c7a872ac9",
    "window_gain/evidence/windows-10882.json": "882a984de2fc6696a8843069dd297de698118502b0f54d4d7fc57c9193798982",
    "window_gain/evidence/windows-11394.json": "c07a29af468f57ca3de0861af3787707e243c222e4fef5fadcfb36527086c48e",
    "window_gain/evidence/windows-11650.json": "bccae1c3e62ae44229bd33242ddede11cd3189c2d91ede39fc4cd58f38e69144",
    "window_gain/evidence/windows-11778.json": "c857979a45f67b4481f128c1c52814d31277ed89f51447bf7937975bd0d67776"
}
PINS = {n: {k: _ARCHIVE[k] for k in paths(n)} for n in (10882, 11394, 11650, 11778)}


def _fields(row, **expected):
    need(b.digest({k: row[k] for k in expected}) == b.digest(expected))


def _cell(row, domains=curve.DOMAINS, *, signed=False):
    need(set(row["by_domain"]) == set(domains))
    values = tuple(row["by_domain"][d] for d in domains)
    point, (lo, hi) = row["mean"], row["ci95"]
    need(all(type(v) is float and isfinite(v) for v in (*values, point, lo, hi)))
    need(lo <= hi and (signed or min(lo, *values) >= 0))
    curve.eq(point, fsum(values) / len(values))
    return values


def _windows(w, step):
    width = curve.ORDER[step]
    _fields(
        w,
        version="cycle-four-window-gain-v1",
        ticket=TICKET,
        step=step,
        cap=width,
        positions=curve.POSITIONS[step],
        split="development",
        seed=42,
        implementation="171c354becb40f4e9aaa6abbe0509a5d17f260654a97e7c096d3fb0e8b6ed66d",
    )
    r = w["results"]
    _fields(r, draws=10000, seed=42)
    need(set(w["readers"]) == set(r["injected"]["arms"]) == set(ARMS))
    metadata = w["readers"].values()
    need(all(b.pin(x["corpus"]) and b.pin(x["evidence"]) for x in metadata))
    need(len({x["corpus"] for x in metadata}) == 1)
    need(len({x["evidence"] for x in metadata}) == 4)
    _fields(r["ordinary"], cases=ORDINARY)
    _fields(r["injected"], cap=width)
    need(b.pin(r["injected"]["cases"]))
    for name, n, cap, domains in (
        ("ordinary", 256, 16384, curve.DOMAINS),
        ("constructed", 40, width, LANG),
    ):
        panel = r[name]
        _fields(panel, suffix=256, documents=n, cap=cap, targets=TARGETS[name])
        need(b.pin(panel["cases"]))
        losses = panel["metrics"]["nll"]
        for arm in ARMS:
            short = _cell(losses[arm + "_4k"], domains)
            full = _cell(losses[arm + "_full"], domains)
            gains = _cell(losses[arm + "_gain"], domains, signed=True)
            for a, z, diff in zip(short, full, gains, strict=True):
                curve.eq(a - z, diff)
    return r["ordinary"]["metrics"]["nll"], r["constructed"]["metrics"]["nll"]


def _probes(rows, gate, width):
    need(set(rows) == {"all", *LANG})
    total = rows["all"]
    for d, item in rows.items():
        n = 40 if d == "all" else 20
        _fields(item, n=n)
        gap = item["min_gap"]
        need(type(gap) is int and (262144 if width == 524288 else 0) < gap < width)
        need(item["net"] == item["exact"] - item["removed"])
        need(item["latest"] + item["stale"] <= n)
        need(item["hit"] <= item["shortlist_hit"] <= item["candidate_hit"])
        for k in (
            "exact",
            "removed",
            "net",
            "latest",
            "stale",
            "first",
            "hit",
            "shortlist_hit",
            "candidate_hit",
            "region_hit",
        ):
            need(type(item[k]) is int and 0 <= item[k] <= n)
            if d == "all":
                need(item[k] == sum(rows[lang][k] for lang in LANG))
            elif k in gate[d]:
                need(item[k] == gate[d][k])
        if d != "all":
            need(gap == gate[d]["min_gap"])
    need(total["min_gap"] == min(rows[d]["min_gap"] for d in LANG))
    return total


def _shared(step, shared, old, bounds, pins):
    readers = shared["readers"]
    need(set(readers) == set(ARMS))
    curve.check(
        step,
        dict(shared, readers={"F2": readers["F2"]}, differences=None),
        old["results"],
        bounds["F2", step],
    )
    for arm, result in readers.items():
        anchor = bounds[arm, step]
        _fields(
            result["header"],
            panel=curve.PANEL,
            seed=42,
            split="development",
            precision="cpu-bf16",
            plan=curve.DESIGN,
            text_parameters=200693283,
            boundary=pins[f"boundary_snapshot/evidence/{arm}-{step}.json"],
            implementation="1d37a2a827693bacb18e90998ca5cf71b5162e3f306bd7c194b9e49b1a9104ea",
            identity=dict(
                arm=arm,
                step=step,
                positions=curve.POSITIONS[step],
                cycle=4,
                seed=42,
                checkpoint=anchor["checkpoint"],
                release=b.RELEASE,
                source=b.SOURCE,
            ),
        )
        native = result["native"]["base"]
        curve.subtract(result["gap"]["base"], native, shared["qwen"]["base"])
        curve.subtract(
            result["pointer_gain"]["base"], result["pointer_off"]["base"], native
        )
        need(min(curve.values(native)) >= 0)
    for x, y in (("F1", "F2"), ("H1", "H2"), ("H2", "F2")):
        curve.subtract(
            shared["differences"][f"{x}_minus_{y}"]["native"]["base"],
            readers[x]["native"]["base"],
            readers[y]["native"]["base"],
        )


def _relative(cells):
    left = _cell(cells["one_long"])
    right = _cell(cells["two_long"])
    diff = _cell(cells["long"], signed=True)
    rel = cells["relative"]
    need(set(rel["by_domain"]) == set(curve.DOMAINS))
    for d, a, z, delta in zip(curve.DOMAINS, left, right, diff, strict=True):
        need(a > 0)
        curve.eq(delta, a - z)
        curve.eq(rel["by_domain"][d], delta / a)
    # The ratio of means differs from a mean of four domain-specific ratios.
    point, (lo, hi) = rel["mean"], rel["ci95"]
    need(
        all(type(x) is float and isfinite(x) for x in (lo, point, hi)) and lo <= hi <= 1
    )
    curve.eq(point, cells["long"]["mean"] / cells["one_long"]["mean"])
    _fields(
        rel,
        target=0.005,
        positive_lower=lo > 0,
        positive_estimate=point > 0,
        estimate_at_target=point >= 0.005,
        lower_above_target=lo > 0.005,
    )
    return [100 * x for x in (point, lo, hi)]


def _cost(cost, step, family, ordinary, bounds):
    grid = GRIDS[step]
    _fields(
        cost,
        version="terminal-cost-v1",
        step=step,
        seed=42,
        split="development",
        positions=curve.POSITIONS[step],
        trained_width=curve.ORDER[step],
        ordered=ORDINARY,
        parents=256,
        targets=65536,
        draws=10000,
        units="aggregate H100 hours",
        windows=[4096, 16384],
        primary=step == 11778,
        eligible_for_selection=False,
        design="410c89ec180f7747489dc892b303a9594d7c8876950e21f1651bbcc5dbe47b21",
        code="197d9aa1e8fec2017ab1e554123b477517efae40b477c89e986657059c21011b",
    )
    need(set(cost["costs"]) == set(map(str, grid)))
    need(set(cost["inputs"]) == {f"all-{n}.json" for n in grid[1:]})
    need(all(b.pin(x) for x in cost["inputs"].values()))
    arms = (family + "1", family + "2")
    pair = cost["results"][family]["credited_hours"]
    times = {}
    for a in arms:
        anchor = bounds[a, step]
        need(cost["boundaries"][a][str(step)] == b.digest(anchor))
        times[a] = [cost["costs"][str(n)][a]["credited_hours"] for n in grid]
        need(all(0 < x < y < float("inf") for x, y in zip(times[a], times[a][1:])))
        curve.eq(times[a][-1], anchor["cumulative_optimizer_gpu_hours"])
    left, right = (times[a][-1] for a in arms)
    budget = min(left, right)
    spans = {}
    for a, values in times.items():
        if values[0] > budget:
            spans[a] = None
            continue
        i = max(k for k, v in enumerate(values) if v <= budget)
        j = min(k for k, v in enumerate(values) if v >= budget)
        spans[a] = dict(
            earlier=grid[i],
            later=grid[j],
            earlier_cost=values[i],
            later_cost=values[j],
            earlier_positions=b.positions(grid[i]),
            later_positions=b.positions(grid[j]),
            exact=i == j,
            later_weight=(
                0.0 if i == j else (budget - values[i]) / (values[j] - values[i])
            ),
        )
    available = None not in spans.values()
    _fields(
        pair,
        start=grid[0],
        step=step,
        positions=curve.POSITIONS[step],
        budget=budget,
        baseline_cost=left,
        cost=right,
        brackets=spans,
        bracketed=available,
        start_positions=b.positions(grid[0]),
        start_costs={a: times[a][0] for a in arms},
        overhead_hours=right - left,
        relative_overhead=right / left - 1,
        reason=None if available else "before_first",
    )
    effects = pair["effects"]
    need(
        set(effects)
        == ({"same", "interpolated", "before", "after"} if available else {"same"})
    )
    for arm, key in zip(arms, ("one_long", "two_long"), strict=True):
        need(effects["same"][key] == ordinary[arm + "_full"])
    _relative(effects["same"])
    if not available:
        _fields(pair, caution=True, first_interval=None, observed_signs_disagree=None)
        return None
    first = any(not s["exact"] and s["earlier"] == grid[0] for s in spans.values())
    x, y = (_relative(effects[k])[0] for k in ("before", "after"))
    disagree = (x > 0) != (y > 0) or (x < 0) != (y < 0)
    _fields(
        pair,
        first_interval=first,
        observed_signs_disagree=disagree,
        caution=first or disagree,
    )
    cells = effects["interpolated"]
    for arm, key in zip(arms, ("one_long", "two_long"), strict=True):
        w = spans[arm]["later_weight"]
        before, after = (effects[k][key] for k in ("before", "after"))
        if spans[arm]["exact"]:
            need(before == after == cells[key] == ordinary[arm + "_full"])
        for x, y, z in zip(_cell(before), _cell(after), _cell(cells[key]), strict=True):
            curve.eq((1 - w) * x + w * y, z)
    return _relative(cells)


def stage(step, pins, base=BASE):
    """Validate a complete stage against caller-witnessed, raw file digests."""
    names = paths(step)
    need(type(pins) is dict and set(pins) == set(names) and pins[OLD] == curve.OLD)
    need(all(b.pin(v) for v in pins.values()) and len(set(pins.values())) == len(names))
    docs = {k: b.read(Path(base) / k, pins[k]) for k in names}
    try:
        return _assemble(step, pins, names, docs)
    except (LookupError, TypeError, ArithmeticError, AttributeError) as exc:
        raise ValueError("malformed milestone evidence") from exc


def _assemble(step, pins, names, docs):
    windows, shared, old = (docs[k] for k in names[:3])
    width = curve.ORDER[step]
    ordinary, packed = _windows(windows, step)
    bounds = {
        (a, step): docs[f"boundary_snapshot/evidence/{a}-{step}.json"] for a in ARMS
    }
    need(len({v["checkpoint"] for v in bounds.values()}) == 4)
    prior = {}
    for n in curve.ORDER:
        if n > step:
            break
        for a in ARMS:
            card = docs[f"gate_margins/evidence/{a}-{n}.json"]
            _fields(card, arm=a, step=n, passed=True, registration=TICKET, seed=42)
            prior[a, n] = card
    readers = {}
    for a in ARMS:
        anchor = bounds[a, step]
        _fields(anchor, arm=a, step=step)
        verify_boundary(anchor)
        card = prior[a, step]
        link(card, prior, bounds)
        gate = card["primary"]["domains"]
        _fields(
            windows["readers"][a],
            blocked=None,
            reported_gate=True,
            checkpoint=anchor["checkpoint"],
        )
        full = ordinary[a + "_full"]
        curve.eq(full["mean"], anchor["development_nll"])
        for d in curve.DOMAINS:
            curve.eq(full["by_domain"][d], gate[d]["native16"])
            curve.eq(ordinary[a + "_4k"]["by_domain"][d], gate[d]["short"])
        probes = _probes(windows["results"]["injected"]["arms"][a], gate, width)
        gain = packed[a + "_gain"]
        lo, hi = gain["ci95"]
        readers[a] = dict(
            nll16=full["mean"],
            nll4=packed[a + "_4k"]["mean"],
            nllfull=packed[a + "_full"]["mean"],
            penalty=[-gain["mean"], -hi, -lo],
            exact=probes["exact"],
            removed=probes["removed"],
            revised=probes["latest"],
            stale=probes["stale"],
            optimizer_hours=anchor["cumulative_optimizer_gpu_hours"],
            bpb=shared["readers"][a]["native"]["base"]["mean"],
        )
    _shared(step, shared, old, bounds, pins)
    return dict(
        step=step,
        width=width,
        positions=curve.POSITIONS[step],
        readers=readers,
        qwen_bpb=shared["qwen"]["base"]["mean"],
        cost={
            family: (
                _cost(docs[names[-1]], step, family, ordinary, bounds)
                if step in GRIDS
                else None
            )
            for family in ("F", "H")
        },
    )
