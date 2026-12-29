"""Exclusive generated state, one path per slot. Never accept a user checkpoint."""

import fcntl
from hashlib import sha256
import os
import stat

import torch

from data import check, sha
from long_training import contract as c
from . import protocol as p

LOCK = ".transfer-profile.lock"
SNAPSHOT = ".generated-step-1.pt"
RECORD = "receipt.json"
OUTPUT = "calibration.json"
MAX_OVERHEAD = 32 * 2**20


def private(path, directory=False):
    check(path.is_absolute() and path.resolve() == path, "redirected private path")
    s = path.stat()
    ok = stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and s.st_nlink == 1
    check(
        ok and s.st_uid == os.geteuid() and not s.st_mode & 0o077,
        "private owner-only storage required",
    )
    return (s.st_dev, s.st_ino)


def create(path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    return os.fdopen(fd, "wb")


def publish(path, record):
    raw = c.canonical(record)
    check(len(raw) <= p.MAX_RECORD, "unexpected record size")
    with create(path) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    private(path)
    digest = sha256(raw).hexdigest()
    check(sha(path) == digest, "record readback mismatch")
    return digest


class Scratch:
    """Only the owner on rank zero claims the exclusive slot and writes bytes."""

    def __init__(self, root, slot):
        check(slot in p.SLOTS or slot is None, "unrecognized slot")
        self.root = root
        self.slot = root / slot if slot else None
        self.fd = self.anchor_inode = self.slot_inode = None

    def acquire(self, *, verify=False, prior=None):
        check(not self.root.is_relative_to(p.ROOT), "external scratch only")
        private(self.root, True)
        self.fd = os.open(
            self.root / LOCK, os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT if self.slot else 0), 0o600
        )
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            s = os.fstat(self.fd)
            check(private(self.root / LOCK) == (s.st_dev, s.st_ino), "detached lock")
            present = {x.name for x in self.root.iterdir()}
            permitted = {LOCK, *p.SLOTS}
            if verify:
                permitted.add(OUTPUT)
            check(present <= permitted, "scratch contains unrelated files")
            for name in present.intersection(p.SLOTS):
                folder = self.root / name
                private(folder, True)
                check({x.name for x in folder.iterdir()} == {RECORD}, "incomplete earlier path")
                private(folder / RECORD)
                if prior is not None:
                    prior(name, folder / RECORD)
            if self.slot is not None:
                check(self.slot.name not in present, "one attempt per path")
                self.slot.mkdir(mode=0o700)
                self.slot_inode = private(self.slot, True)
            else:
                check(present == permitted, "four completed paths required")
                if verify:
                    private(self.root / OUTPUT)
        except BaseException:
            self.close()
            raise

    def assert_slot(self):
        check(
            self.fd is not None and self.slot_inode and private(self.slot, True) == self.slot_inode,
            "wrong scratch owner",
        )

    def drop(self):
        if self.anchor_inode is not None:
            self.assert_slot()
            file = self.slot / SNAPSHOT
            check(private(file) == self.anchor_inode, "replaced scratch state")
            file.unlink()
            self.anchor_inode = None

    def close(self):
        try:
            self.drop()
        finally:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None

    def save(self, student, opt, meta, rng):
        self.assert_slot()
        file = self.slot / SNAPSHOT
        with create(file) as f:
            s = os.fstat(f.fileno())
            self.anchor_inode = (s.st_dev, s.st_ino)
            torch.save(
                dict(model=student.state_dict(), optimizer=opt.state_dict(), meta=meta, rng=rng), f
            )
            f.flush()
            os.fsync(f.fileno())
        check(private(file) == self.anchor_inode, "scratch file identity")
        return dict(sha256=sha(file), bytes=file.stat().st_size)


def random_state(device):
    return dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )


def restore(slot, proof, model, opt, recipe, meta, rank, device, *, tensor_bytes):
    """Map the one locally generated step-1 archive. Check before mutation."""
    private(slot, True)
    path = slot / SNAPSHOT
    before = private(path)
    check(
        tensor_bytes <= proof["bytes"] == path.stat().st_size <= tensor_bytes + MAX_OVERHEAD
        and c.is_hash(proof["sha256"])
        and sha(path) == proof["sha256"],
        "wrong scratch receipt",
    )
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    check(
        private(path) == before
        and set(data) == {"model", "optimizer", "meta", "rng"}
        and data["meta"] == meta
        and len(data["rng"]) == p.WORLD
        and 0 <= rank < p.WORLD,
        "wrong scratch state",
    )
    c.optimizer_boundaries(data, model, opt, recipe, 1, c.TOKENS[1])
    saved = data["rng"][rank]
    check((saved["cuda"] is not None) == (device.type == "cuda"), "missing rank RNG state")
    opt.zero_grad(set_to_none=True)
    opt.state.clear()
    model.load_state_dict(data["model"], strict=True)
    opt.load_state_dict(data["optimizer"])
    torch.set_rng_state(saved["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda"], device)
    with torch.no_grad():
        values = list(model.state_dict().values()) + [
            x[k] for x in opt.state.values() for k in ("exp_avg", "exp_avg_sq")
        ]
        norms = torch.stack(
            [torch.linalg.vector_norm(v.float()) for v in values if v.is_floating_point()]
        )
        check(bool(torch.isfinite(norms).all()), "nonfinite restored state")


@torch.no_grad()
def stamp(net, opt=None):
    """Compact identity over all tensors, separately from the complete checkpoint hash."""
    values = []
    for x in net.parameters():
        values.append(x)
        if opt is not None and x.requires_grad:
            values.extend(opt.state[x][key] for key in ("exp_avg", "exp_avg_sq", "step"))
    samples = (
        torch.cat(
            [
                x.detach().reshape(-1)[:: max(1, x.numel() // 16)][:16].float().to(values[0].device)
                for x in values
            ]
        )
        .cpu()
        .contiguous()
    )
    check(torch.isfinite(samples).all().item(), "nonfinite sampled state")
    return sha256(samples.numpy().tobytes()).hexdigest()
