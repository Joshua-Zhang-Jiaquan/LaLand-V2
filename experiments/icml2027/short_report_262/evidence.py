"""Link the witnessed short-reader summary to public F2 development receipts."""

from hashlib import sha256
import json
from pathlib import Path
import re

from boundary_snapshot import RELEASE, SOURCE, pin
from boundary_snapshot.report import verify as verify_boundary
from gate_margins.table import TICKET, link
from restart_audit import digest, file_hash

from . import estimate, keys, near, require, values, verify_results

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "d12b00036f824dd41fe51546573ba9b1503230c581d99808dc55f5d9e6803a79"
COVERAGE = "54704a1a5316e1926acee2998e79fa137b757efe151f732b710dde34f99a27db"
# Pre-recovery cycle-four campaign identity, the historical_reader snapshot.
MODEL = "a11733dceaa52283e166025077e39f5483e6fe46d05cf91131656d715ad761a6"
FIRST = "9ea0768fd6ba900c46e9dbcf237ef067f8608d3d315421f4f1580f3b3bfb7d28"
STUDY = dict(
    version="short-reader-262-v1",
    split="development",
    population="constructed",
    arm="F2",
    step=11650,
    positions=8926258176,
    seed=42,
    width=262144,
    short=4096,
    design=DESIGN,
    pairs=20,
    targets=10240,
    mutations=8,
    select=False,
)
PINS = (
    "reader",
    "code",
    "boundary",
    "chain",
    "primary",
    "extra",
    "inputs",
    "docs",
    "anchors",
    "archive",
)
CODE = (
    "short_reader_262/__init__",
    "short_reader_262/__main__",
    "short_reader_262/neural",
    "short_reader_262/index",
    "suffix_cache/engine",
    "suffix_cache/oracle",
    "distant_sums/custody",
    "donor_65/members",
    "donor_65/score",
    "remote_cues/__main__",
)
NEURAL = (
    "short_reader_262/neural",
    "source_262/eligibility",
    "cycle_four_audit/gates",
    "window_gain/__main__",
    "boundary_snapshot/__init__",
    "evaluation/development",
    "donor_65/members",
    "donor_65/score",
    "matched_remote/observation",
    "scope_pages/__init__",
    "architecture/archive",
    "architecture/lexical",
    "remote_cues/intervention",
    "copy_state/dense",
    "fixed_131/__main__",
    "remote_endpoint/eligibility",
    "within_width/analysis",
)
WINDOW = ROOT / "window_gain/evidence/windows-11650.json"


def unique(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "duplicate field")
    return row


def payload(path):
    require(path.is_file() and not path.is_symlink(), "missing or redirected public file")
    return path.read_bytes()


def read(path, expected=None):
    raw = payload(path)
    if expected is not None:
        require(pin(expected) and sha256(raw).hexdigest() == expected, "wrong SHA-256")
    obj = json.loads(raw, object_pairs_hook=unique)
    require(type(obj) is dict, "expected JSON object")
    return obj


def exact(row, fields):
    require(
        type(row) is dict
        and all(k in row and type(row[k]) is type(v) and row[k] == v for k, v in fields.items()),
        "changed public identity",
    )


def hashes(files):
    return [file_hash(ROOT / (name + ".py")) for name in files]


def source(meta):
    require(file_hash(ROOT / "short_reader_262/DESIGN.md") == DESIGN, "design drift")
    coverage = read(ROOT / "donor_65/coverage.json", COVERAGE)
    require(
        coverage["source"] == file_hash(ROOT / "donor_65/members.py")
        and all(
            c["rows"] == 20 and c["opportunities"]["65536"] == 0
            for c in coverage["domains"].values()
        ),
        "coverage drift",
    )
    # The recorder's code digest omits the posting class and statistics helper.
    require(
        file_hash(ROOT / "suffix_cache/index.py")
        == "97427656f56a8060c6edc73c964f3dcbaea15034cece4e2f04131d28394c5448"
        and file_hash(ROOT / "window_gain/__init__.py")
        == "dd6b92c2a238023c36bc9322b605e0602ea372a1ac5f0b02b634e96bdd1a98ed",
        "index or resampling source drift",
    )
    files = {p.name: file_hash(p) for p in (ROOT / "distant_sums").glob("*.py")}
    reader = digest(dict(model=MODEL, torch=meta["torch"], files=files))
    code = digest(hashes(NEURAL))
    require(
        meta["code"] == digest([*hashes(CODE), reader])
        and code == "d184dee646294490d5ac3c7687df6940c48e6c09f3fb6a01402159e7dae07587",
        "wrong scoring code",
    )
    return dict(coverage=COVERAGE, release=coverage["release"], reader=reader, code=code)


def past():
    prefix = ROOT / "gate_margins/evidence"
    return (
        read(
            ROOT / "boundary_snapshot/evidence/F2-11514.json",
            "f184dbcddffaea4d0b17a91f30f6facee3006ca5653a3536b6db6315f7394f8b",
        ),
        {
            ("F2", 10882): read(
                prefix / "F2-10882.json",
                "68f06df832539d9f59dbca2ef6113ad25d39587c8eb1e892fd5beb620e592363",
            ),
            ("F2", 11394): read(
                prefix / "F2-11394.json",
                "fbecb394f25bb24f3d971a1c28cc5a866e10d33320c588ee531043367f2a327e",
            ),
        },
    )


def decisions(meta, boundary, gate):
    prior, history = past()
    exact(
        boundary,
        dict(
            arm="F2",
            seed=42,
            step=11650,
            previous=11514,
            width=262144,
            positions=STUDY["positions"],
            checkpoint=meta["reader"],
            reported_gate=True,
        ),
    )
    verify_boundary(boundary, prior)
    side = boundary["sidecars"]
    require(all(side[k] == prior["sidecars"][k] for k in ("profile", "replay")), "changed stage")
    exact(side, dict(development=meta["primary"], extra=meta["extra"]))
    exact(
        gate,
        dict(
            arm="F2",
            step=11650,
            seed=42,
            split="development",
            registration=TICKET,
            chain=meta["chain"],
            passed=True,
        ),
    )
    link(gate, history, {("F2", 11650): boundary})
    chain = [
        FIRST,
        history["F2", 10882]["previous"],
        *[v["chain"] for v in history.values()],
        gate["chain"],
    ]
    require(
        len({meta["reader"], meta["boundary"], *chain, *side.values()}) == 13, "crossed commitments"
    )
    return chain


def verify_window(meta, window, chain, implementation):
    exact(
        window,
        dict(
            version="cycle-four-window-gain-v1",
            ticket=TICKET,
            cap=262144,
            seed=42,
            step=11650,
            positions=STUDY["positions"],
            split="development",
        ),
    )
    readers = window["readers"]
    keys(readers, ("F1", "F2", "H1", "H2"))
    for field in ("evidence", "checkpoint"):
        pins = [r[field] for r in readers.values()]
        require(all(map(pin, pins)) and len(set(pins)) == 4, "unmatched window readers")
    require(
        len({r["corpus"] for r in readers.values()}) == 1 and pin(readers["F2"]["corpus"]),
        "window corpus",
    )
    r = readers["F2"]
    exact(r, dict(checkpoint=meta["reader"], reported_gate=True))
    require(r["blocked"] is None or r["blocked"] is False, "held reader")
    result = window["results"]
    exact(result, dict(seed=42, draws=10000))
    panel = result["constructed"]
    exact(panel, dict(documents=40, suffix=256, cap=262144))
    previous = read(
        ROOT / "window_gain/evidence/windows-11394.json",
        "c07a29af468f57ca3de0861af3787707e243c222e4fef5fadcfb36527086c48e",
    )
    probe = previous["results"]["constructed"]
    require(pin(panel["cases"]) and panel["targets"] == probe["targets"], "changed suffix panel")
    scores = panel["metrics"]["nll"]
    for arm in readers:
        require(type(readers[arm]["reported_gate"]) is bool, "incomplete four-reader endpoint")
        short, long, gain = [scores[arm + suffix] for suffix in ("_4k", "_full", "_gain")]
        estimate(short, units=20)
        estimate(long, units=20)
        estimate(gain, signed=True)
        for a, b, c in zip(values(short), values(long), values(gain), strict=True):
            require(near(a - b, c), "window loss difference")
    for base, name in (("short", "F2_4k"), ("long", "F2_full")):
        gpu = meta["results"]["native"][base]["gpu"]
        require(near(gpu, scores[name]["mean"]), "GPU reference differs")
    # The 131K probe at this checkpoint reuses the earlier 131K constructed
    # cases. Only their case identity enters the binding, never their old NLLs.
    identity = dict(
        arm="F2",
        cycle=4,
        step=11650,
        seed=42,
        positions=STUDY["positions"],
        checkpoint=meta["reader"],
        source=SOURCE,
        release=RELEASE,
    )
    header = dict(
        version="short-reader-262-neural-v1",
        design=DESIGN,
        split="development",
        checkpoint=meta["reader"],
        identity=identity,
        boundary=meta["boundary"],
        chain=meta["chain"],
        decisions=chain,
        registration=TICKET,
        evidence=r["evidence"],
        primary=meta["primary"],
        extra=meta["extra"],
        precision="cpu-bf16",
        constructed=panel["cases"],
        probe_constructed=probe["cases"],
        **implementation,
    )
    require(digest(header) == meta["inputs"], "different neural input binding")


def verify(path, expected, *, publication=False):
    """Authenticate one public aggregate. Return its JSON and whether full linkage passed."""
    require(pin(expected) and type(publication) is bool, "supply a separate SHA-256 witness")
    try:
        meta = read(Path(path), expected)
        keys(meta, {*STUDY, *PINS, "results", "torch", "numpy"})
        exact(meta, STUDY)
        pins = [meta[k] for k in (*PINS, "design")]
        require(all(map(pin, pins)) and len(set(pins)) == len(pins), "missing or duplicate pins")
        for key in ("torch", "numpy"):
            require(
                type(meta[key]) is str
                and re.fullmatch(r"[0-9]+\.[0-9]+[a-zA-Z0-9_.+-]{0,64}", meta[key]),
                "invalid runtime version",
            )
        implementation = source(meta)
        boundary = read(ROOT / "boundary_snapshot/evidence/F2-11650.json", meta["boundary"])
        gate = read(ROOT / "gate_margins/evidence/F2-11650.json")
        chain = decisions(meta, boundary, gate)
        verify_results(meta["results"])
        full = WINDOW.exists() or WINDOW.is_symlink()
        require(full or not publication, "publication requires windows-11650.json")
        if full:
            verify_window(meta, read(WINDOW), chain, implementation)
        return meta, full
    except (KeyError, TypeError, OverflowError, AttributeError, IndexError) as exc:
        raise ValueError("malformed evidence") from exc
