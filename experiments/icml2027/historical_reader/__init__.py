"""Run historical analysis in an isolated child with the original reader files."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORIGINAL = "b8ea98d445d41362db501667e3d39ba0092fba7186c75afc28292695dbda1fba"
REGISTERED = "1b74f700537bb73fc2ba992a1903513e67b4e3db00c701470375f35f04d7e50f"
MODULES = {
    "copy_state.development",
    "copy_state",
    "copy_late.development",
    "stable_copy",
    "stable_transfer",
    "source_65.run",
    "source_far.run",
    "order_65.run",
    "read_paths.run",
    "source_131.run",
    "shared_interruption.paired",
    "shared_interruption.score",
    "pointer_posterior.qualify",
    "pointer_posterior.panel",
    "pointer_posterior.paired",
    "pointer_posterior.long.run",
    "pointer_posterior.crop.run",
    "capped_memory.run",
    "suffix_cache.run",
    "suffix_transfer.run",
    "suffix_repeats.run",
    "suffix_history.run",
    "suffix_history_verify",
    "suffix_trajectory",
    "match_scope.development",
    "match_scope.mechanism",
    "read_tradeoff.run",
    "read_tradeoff.packed",
    "decoder_checks.run",
    "reader_cost",
    "gate_margins",
    "shared_overlay.capture",
    "shared_overlay.run",
    "suffix_verify",
    "sparse_greedy.audit",
    "sparse_greedy.diagnose",
    "sparse_greedy.retained",
}


def checked(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected an ordinary analysis file")
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"unverified analysis file {path.name}")
    return content


@contextmanager
def snapshot(source=ROOT / "cycle_four"):
    """Copy verified reader inputs into a fresh private location without touching the checkout."""
    inventory = json.loads(checked(HERE / "files.json", REGISTERED))
    actual = {p.name for p in source.iterdir() if p.suffix in (".py", ".sh")}
    if set(inventory) != actual or inventory.get("review.py") != ORIGINAL:
        raise ValueError("changed cycle four inventory")
    with TemporaryDirectory(prefix="cycle4-analytics-") as temporary:
        root = Path(temporary)
        folder = root / "cycle_four"
        folder.mkdir(mode=0o700)
        for name, pin in inventory.items():
            value = HERE / "assets" / name if name == "review.py" else source / name
            (folder / name).write_bytes(checked(value, pin))
        yield root


def launch(args, capture=False):
    with snapshot() as root:
        paths = [
            str(root),
            str(ROOT),
            str(ROOT.parent / "hl-block200"),
            str(ROOT.parents[1]),
        ]
        paths.extend(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p)
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(paths),
            PYTHONDONTWRITEBYTECODE="1",
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        return subprocess.run(
            [sys.executable, "-B", "-P", *args],
            env=env,
            text=True,
            check=True,
            stdout=subprocess.PIPE if capture else None,
        )


def authenticated_fits():
    # Use the original verifier in a new process. The parent module cache must stay untouched.
    code = (
        "import json\nfrom copy_state.development import fixed\n"
        "print(json.dumps(sorted(fixed())))\n"
    )
    return json.loads(launch(["-c", code], capture=True).stdout)
