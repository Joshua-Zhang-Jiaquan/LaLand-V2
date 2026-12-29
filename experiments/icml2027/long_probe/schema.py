"""Fixed workload, rank aggregation and independent arithmetic verification."""

from dataclasses import asdict, dataclass
import math
import re
import statistics

WORLD = 8
WARMUP = 2
REPEATS = 5
BASE = 130127
VERSION = "long-probe-v1"
METHODS = ("original", "sparse", "grouped")
CORRECTION = ("additive", "initial", "decay", "contrast", "adversarial")
DENSE = ((4096, 8192), (128, 65536))
PREFIX = ("lexical-persistent", "indexed-ar")


@dataclass(frozen=True)
class Case:
    name: str
    width: int
    segment: int = 4096
    batch: int = 1
    heads: int = 2
    dim: int = 64
    prior: int = 0
    pattern: str = "random"
    checkpoint: bool = False

    def __post_init__(self):
        if any(
            type(x) is not int
            for x in (self.width, self.segment, self.batch, self.heads, self.dim, self.prior)
        ):
            raise ValueError("integer shapes required")
        if not (
            0 <= self.prior < self.width <= 65536
            and 32 <= self.segment <= 4096
            and self.segment % 32 == 0
            and self.prior % 32 == 0
            and (self.width - self.prior) % self.segment == 0
        ):
            raise ValueError("unaligned or excessive context")
        if not (
            1 <= self.batch <= 2
            and 1 <= self.heads <= 4
            and 1 <= self.dim <= 64
            and self.batch * self.width * self.heads * self.dim <= 65536 * 256
        ):
            raise ValueError("excessive payload")
        if self.pattern not in ("random", "repeat", "empty") or type(self.checkpoint) is not bool:
            raise ValueError("unknown workload")

    @property
    def cuts(self):
        return (self.width - self.prior) // self.segment


GRID = (
    Case("batched", 4096, batch=2),
    Case("no-pages", 16384, batch=2, pattern="empty"),
    Case("repeated", 16384, batch=2, pattern="repeat"),
    Case("prior", 32768, batch=2, prior=4096),
    Case("shared", 65536),
    Case("hot-page", 65536, pattern="repeat"),
    Case("wide", 65536, heads=4),
    Case("replay", 65536, segment=1024, checkpoint=True),
)
INTERVAL = (
    "max_wall_ms",
    "max_forward_ms",
    "max_backward_ms",
    "max_allocated_bytes",
    "max_reserved_bytes",
    "max_extra_bytes",
)
KV_FIELDS = (
    "sum_output_values",
    "sum_gradient_values",
    "sum_forward_diff",
    "sum_gradient_diff",
    "sum_reference_forward_diff",
    "sum_invalid_reads",
    "max_gradient_abs",
    "max_gradient_rel_l2",
    "max_reference_grad_abs",
    "max_reference_grad_rel_l2",
)
DENSE_FIELDS = (
    "sum_native_conflict",
    "sum_forward_flops",
    "sum_backward_flops",
    "sum_forward_rectangle",
    "sum_backward_rectangle",
    "sum_forward_diff",
    "sum_gradient_diff",
    "max_gradient_rel_l2",
    "max_baseline_grad_rel_l2",
    "max_reference_abs",
    "max_future_abs",
)
CORRECTION_FIELDS = (
    "sum_coordinates",
    "sum_flagged",
    "sum_nonpositive",
    "sum_nonpositive_queries",
    "sum_exact_bank_diff",
    "max_state_rel_l2",
    "max_replay_state_rel_l2",
    "max_mass_rel",
    "max_replay_mass_rel",
    "max_read_abs",
    "max_replay_read_abs",
    "max_gradient_rel_l2",
)
PREFIX_FIELDS = (
    "sum_route_diff",
    "sum_forbidden",
    "sum_prefix_prediction_diff",
    "max_future_abs",
    "max_live_abs",
)
FAILURES = {"out_of_memory", "unsupported", "runtime", "numerical", "invalid", "unexpected"}


def require(ok):
    if not ok:
        raise ValueError("inconsistent synthetic profile")


def valid(record, fields):
    require(type(record) is dict and set(record) == set(fields))
    for key, value in record.items():
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
        if key.startswith("sum_") or key.endswith("_bytes"):
            require(type(value) is int)


def reduce_rows(parts, fields):
    require(len(parts) == WORLD)
    for row in parts:
        valid(row, fields)
    return {k: (sum if k.startswith("sum_") else max)(row[k] for row in parts) for k in fields}


def expected_dense(q, k, heads=10, dim=64):
    visible = q * (k - q) + q * (q + 1) // 2
    return dict(
        sum_forward_flops=4 * heads * dim * visible * WORLD,
        sum_backward_flops=10 * heads * dim * visible * WORLD,
        sum_forward_rectangle=4 * heads * dim * q * k * WORLD,
        sum_backward_rectangle=10 * heads * dim * q * k * WORLD,
    )


def expected_kv(c):
    full = c.batch * c.heads * c.dim
    return dict(
        sum_output_values=2 * full * (c.width - c.prior) // 32 * 3 * 16 * WORLD,
        sum_gradient_values=2 * full * c.width * WORLD,
    )


def timing(intervals):
    require(len(intervals) == REPEATS)
    for t in intervals:
        valid(t, INTERVAL)
        require(t["max_wall_ms"] > 0 and t["max_forward_ms"] > 0 and t["max_backward_ms"] > 0)
        require(0 < t["max_extra_bytes"] <= t["max_allocated_bytes"] <= t["max_reserved_bytes"])
    out = {
        k: (statistics.median if k.endswith("_ms") else max)(t[k] for t in intervals)
        for k in INTERVAL
    }
    out["worst_wall_ms"] = max(t["max_wall_ms"] for t in intervals)
    return out


def plan():
    return dict(
        version=VERSION,
        world=WORLD,
        seed=BASE,
        synthetic=True,
        optimizer_updates=0,
        max_width=65536,
        warmup=WARMUP,
        measured=REPEATS,
        grid=[asdict(x) for x in GRID],
        dense=[list(x) for x in DENSE],
        prefixes=list(PREFIX),
        correction=list(CORRECTION),
        archive_methods=list(METHODS),
        case_seed_stride=257,
        cuda_allocator_fraction=0.25,
        dense_query_heads=10,
        dense_kv_heads=2,
        dense_head_dim=64,
        prefix_width=65536,
        timings="median-of-rank-max",
    )


def checks():
    return {
        **{f"correction-{k}": CORRECTION_FIELDS for k in CORRECTION},
        **{f"dense-{q}-{k}": DENSE_FIELDS for q, k in DENSE},
        **{f"prefix-{name}": PREFIX_FIELDS for name in PREFIX},
        **{f"kv-{c.name}-{m}": KV_FIELDS for c in GRID for m in METHODS},
    }


def derive(records):
    """Recompute shape totals, numerical flags and relative wall time from aggregates."""
    expected = checks()
    require(set(records) == set(expected))
    flags = {}
    measurements = {}
    failures = {}
    strict = {}

    def get(key):
        rec = records[key]
        if "error" in rec:
            require(
                set(rec) == {"error", "failed_ranks"}
                and rec["error"] in FAILURES
                and type(rec["failed_ranks"]) is int
                and 1 <= rec["failed_ranks"] <= WORLD
            )
            failures[key] = rec
            flags[key] = False
            return None
        timed = key.startswith("kv-")
        require(set(rec) == ({"stats", "intervals"} if timed else {"stats"}))
        valid(rec["stats"], expected[key])
        if timed:
            measurements[key] = timing(rec["intervals"])
        return rec["stats"]

    for c in CORRECTION:
        key = f"correction-{c}"
        r = get(key)
        if r is None:
            continue
        require(
            r["sum_nonpositive"] <= r["sum_flagged"] <= r["sum_coordinates"]
            and r["sum_coordinates"] == 128 * WORLD
            and r["sum_nonpositive_queries"] <= 160 * WORLD
        )
        flags[key] = (
            r["sum_exact_bank_diff"] == 0
            and r["sum_nonpositive_queries"] == 0
            and r["sum_flagged"] == 0
            and r["max_state_rel_l2"] <= 1e-4
            and r["max_mass_rel"] <= 1e-4
            and r["max_read_abs"] <= 1e-4
            and r["max_gradient_rel_l2"] <= 1e-4
        )
        strict[key + "-positive-replay"] = (
            r["max_replay_state_rel_l2"] <= 1e-4
            and r["max_replay_mass_rel"] <= 1e-4
            and r["max_replay_read_abs"] <= 1e-4
        )
    for q, k in DENSE:
        key = f"dense-{q}-{k}"
        r = get(key)
        if r is None:
            continue
        require(r["sum_native_conflict"] <= WORLD)
        strict[key + "-native-constructor"] = r["sum_native_conflict"] == 0
        strict[key + "-bitwise"] = r["sum_gradient_diff"] == 0 and r["sum_forward_diff"] == 0
        flags[key] = (
            all(r[n] == v for n, v in expected_dense(q, k).items())
            and r["sum_forward_diff"] == 0
            and r["max_future_abs"] == 0
            and r["max_reference_abs"] <= 0.01
            and r["max_gradient_rel_l2"] <= 0.01
            and r["max_baseline_grad_rel_l2"] <= 0.01
        )
    for case in PREFIX:
        key = f"prefix-{case}"
        r = get(key)
        if r is None:
            continue
        flags[key] = (
            r["sum_route_diff"] == r["sum_forbidden"] == r["sum_prefix_prediction_diff"] == 0
            and r["max_future_abs"] == 0
            and r["max_live_abs"] <= 0.05
        )
    for c in GRID:
        reference = f"kv-{c.name}-original"
        for method in METHODS:
            key = f"kv-{c.name}-{method}"
            r = get(key)
            if r is None:
                continue
            require(all(r[n] == v for n, v in expected_kv(c).items()))
            require(
                r["sum_forward_diff"] <= r["sum_output_values"]
                and r["sum_gradient_diff"] <= r["sum_gradient_values"]
            )
            strict[key + "-bitwise"] = r["sum_forward_diff"] == r["sum_gradient_diff"] == 0
            flags[key] = (
                strict[key + "-bitwise"]
                and r["sum_invalid_reads"] == r["sum_reference_forward_diff"] == 0
                and r["max_reference_grad_rel_l2"] <= 0.05
            )
            if reference in measurements:
                raw = measurements[key]
                base = measurements[reference]
                raw["wall_ratio_to_original"] = raw["max_wall_ms"] / base["max_wall_ms"]
                raw["extra_bytes_ratio_to_original"] = (
                    raw["max_extra_bytes"] / base["max_extra_bytes"]
                )
    # Stress observations remain visible. An intentional failure does not
    # turn a completed synthetic diagnostic into a successful correction.
    return dict(
        checks=flags,
        diagnostics=strict,
        measurements=measurements,
        failures=failures,
        training_authorized=False,
        full_model_performance_measured=False,
    )


def verify(report, pin):
    require(set(report) == {"plan", "source_sha256", "stack", "records", "derived", "status"})
    require(re.fullmatch("[0-9a-f]{64}", pin))
    require(report["plan"] == plan() and report["source_sha256"] == pin)
    stack = report["stack"]
    require(set(stack) == {"torch", "cuda", "device", "capability", "memory_bytes"})
    require(
        stack["device"] == "H100"
        and stack["capability"] == [9, 0]
        and type(stack["memory_bytes"]) is int
        and stack["memory_bytes"] >= 32 * 2**30
    )
    require(re.fullmatch(r"[0-9][A-Za-z0-9.+_-]{0,79}", stack["torch"]))
    require(re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}(?:\.[0-9]{1,3})?", stack["cuda"]))
    derived = derive(report["records"])
    require(report["derived"] == derived)
    require(report["status"] == ("incomplete" if derived["failures"] else "complete"))
    return derived
