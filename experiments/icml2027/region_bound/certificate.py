"""Case-free region coverage bounds for three native 16K research screens.

The certificate assumes the pinned, unmodified development inference path.
It measures no answers, loss, training outcome or hidden-state information.
"""

import ast
from hashlib import sha256
import json
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[2]
_FILES = (
    "hl-block200/data.py",
    "hl-block200/evaluate.py",
    "hl-block200/model.py",
    "icml2027/architecture/__init__.py",
    "icml2027/architecture/archive.py",
    "icml2027/architecture/config.py",
    "icml2027/architecture/decoder.py",
    "icml2027/architecture/memory.py",
    "icml2027/architecture/network.py",
    "icml2027/architecture/routing.py",
    "icml2027/campaign/matrix.py",
    "icml2027/controls/__init__.py",
    "icml2027/controls/config.py",
    "icml2027/controls/network.py",
    "icml2027/controls/sparse.py",
    "icml2027/evaluation/controls.py",
    "icml2027/evaluation/development.py",
    "icml2027/training/config.py",
    "icml2027/training/targets.py",
    "icml2027/training/train.py",
)
_MANIFEST = "c1349029864350564122922c0d71214cb1ec5a3fb9580ecc6fa6a146a6108e7a"


def _verify(files):
    """Bind the reviewed branches as well as the numerical constants read below."""
    if set(files) != set(_FILES):
        raise ValueError("unexpected source inventory")
    manifest = "".join(f"{sha256(files[k]).hexdigest()}  {k}\n" for k in sorted(files))
    if sha256(manifest.encode()).hexdigest() != _MANIFEST:
        raise ValueError("source changed, review the read path again")


def _literal(node):
    # The recipe declarations use dict(keyword=literal) inside literal tables.
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values, strict=True)}
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dict"
        and not node.args
        and all(x.arg for x in node.keywords)
    ):
        return {x.arg: _literal(x.value) for x in node.keywords}
    return ast.literal_eval(node)


def _constant(scope, name):
    for node in scope.body:
        if isinstance(node, ast.AnnAssign):
            target = node.target
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        else:
            continue
        if isinstance(target, ast.Name) and target.id == name:
            return _literal(node.value)
    raise ValueError("missing pinned setting")


def _threshold(module):
    (gate,) = (f for f in module.body if isinstance(f, ast.FunctionDef) and f.name == "gate")
    (value,) = (
        ast.literal_eval(c.comparators[0])
        for c in ast.walk(gate)
        if isinstance(c, ast.Compare)
        and isinstance(c.left, ast.Subscript)
        and isinstance(c.left.slice, ast.Constant)
        and c.left.slice.value == "region_hit"
        and len(c.ops) == 1
        and isinstance(c.ops[0], ast.Lt)
    )
    return value


def _bound(pages, width, region_pages, last_evidence_region):
    """Prove disjointness before any ranking. None means this bound is inconclusive."""
    if not (
        all(type(x) is int for x in (pages, width, region_pages, last_evidence_region))
        and 0 <= width < pages
        and region_pages > 0
        and last_evidence_region >= 0
    ):
        raise ValueError("invalid page geometry")
    # routing.latest skips the automatically reserved previous page. A
    # shortlist can discard candidates and add invalid padding only. The four
    # diagnostic regions are drawn exclusively from valid shortlist IDs.
    candidates = range(pages - 1 - width, pages - 1)
    regions = sorted({i // region_pages for i in candidates})
    disjoint = not regions or regions[0] > last_evidence_region
    return dict(
        candidate_pages=width,
        candidate_page_bounds=[candidates[0], candidates[-1]] if width else None,
        possible_regions=regions,
        region_hits_upper_per_language=0 if disjoint else None,
    )


def _width(config, resident):
    """Mirror only the branches with a positional upper bound in routing.select."""
    if config["retrieval"] == "recent":
        return 2
    if config["retrieval"] == "none":
        return 0
    if config["retrieval"] == "exhaustive" and config["correction"] == "evicted":
        return config.get("resident_pages", resident) - 1
    raise ValueError("no positional certificate for this route")


def certificate():
    """Return a reproducible aggregate certificate for the original bilingual probes."""
    files = {k: (_ROOT / k).read_bytes() for k in _FILES}
    _verify(files)

    def parse(path):
        return ast.parse(files[path], filename=path)

    (block,) = (x for x in parse("hl-block200/model.py").body if getattr(x, "name", "") == "Config")
    (config,) = (
        x
        for x in parse("icml2027/architecture/config.py").body
        if getattr(x, "name", "") == "ModelConfig"
    )
    page = _constant(block, "page_size")
    reserve = _constant(block, "block_size")
    resident = _constant(config, "resident_pages")
    span, full_steps, _ = _constant(parse("hl-block200/data.py"), "STAGES")[0]
    languages = _constant(parse("hl-block200/evaluate.py"), "DOMAINS")[:2]
    controls = parse("icml2027/evaluation/controls.py")
    floor = _threshold(parse("icml2027/evaluation/development.py"))
    if (span, reserve, page, floor, _threshold(controls)) != (16384, 32, 16, 14, 14):
        raise ValueError("unexpected geometry or threshold")

    # probe() places the original evidence in one of ten depth bins. The
    # largest possible bin midpoint is 19/20. At 16K even the floating-point
    # expression is strictly inside this last integral region.
    last_region = (19 * (span // 128 - 3)) // 20
    if last_region != int(0.95 * (span // 128 - 3)):
        raise ValueError("ambiguous placement rounding")
    # predict() prepares one read-only block after commit(). Pages.tail()
    # retains absolute offsets. Model.prepare calls routing.select once,
    # before the shared reader bank is consumed by all decoder layers.
    pages = (span - reserve) // page
    matrix = parse("icml2027/campaign/matrix.py")
    common, components = _constant(matrix, "COMMON"), _constant(matrix, "COMPONENTS")
    bounds = {}
    for name in ("15-recent", "16-linear", "20-resident"):
        recipe = {**common, **components[name]}
        # Native retrieval_row passes empty diagnostics and no teacher.
        # Forced page IDs are downstream of region reporting. Supervision
        # can affect the trained ordering inside a legal candidate set.
        width = _width(recipe, resident)
        row = _bound(pages, width, 128 // page, last_region)
        if row["region_hits_upper_per_language"] != 0:
            raise ValueError("region overlap remains possible")
        bounds["s" + name] = dict(
            retrieval=recipe["retrieval"], correction=recipe["correction"], **row
        )

    # S34–36 have no route, while S37/38 cache the last committed block's
    # index for the first answer. Matching buckets can include older pages.
    families = _constant(matrix, "CF")

    def control_ids(key):
        names = _constant(controls, key)
        return ["s" + label for label in families if label.split("-", 1)[1] in names]

    return dict(
        scope="native_16k_development",
        source_manifest_sha256=_MANIFEST,
        source_files=len(files),
        span=span,
        committed_pages=pages,
        languages=list(languages),
        trials_per_language=20,
        region_hits_required_per_language=floor,
        latest_evidence_region=last_region,
        region_metric="shortlist_induced_top4",
        screens=bounds,
        # schedule() adds a tail step to the first stage. train.score maps
        # that step back to 16K and invokes the gate only at stage ends.
        first_training_gate_step=full_steps + 1,
        screen_steps=512,
        controls_without_region_metric=control_ids("UNROUTED"),
        routed_controls_outside_bound=control_ids("ROUTED"),
    )


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, allow_nan=False))
