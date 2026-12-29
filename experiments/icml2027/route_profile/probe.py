"""Independent, untimed comparison of every ordered shortlist on the generated inputs."""

from hashlib import sha256

import torch

from architecture import archive, lexical
from data import check
from route_replay import benchmark, plan
from transfer_qualify import fixture

CUT = 4096
# Independent scalar postings over the exact seed-45 fixture, in rank order.
# Regenerate outside the training release with route_profile.tests.test_oracle.
EXPECTED = (
    "4b15169fed111c03b272cc7cde46c1722f4c85f4f01df313738b84dc187ff0cc",
    "9363f94a27ee5d7470066fedc0f040a7efec5ab59d731360440ba8efda82111a",
    "7d2df8ba7517260427cc49fd2c0c41d937db3b11a5ccef9d897bd13eda9a133d",
    "e63b9d5d8e9b95884abffc2c33ab30d54f4f26a33a039595eb985acccd826868",
    "2b89424aa62665962708ab2e028dd17e36e03cb923d759d975d0ca77d1ed261b",
    "72a1c7d956cd7662d70aa1885c9e046ec03125d7a084b476393ea2b6269df918",
    "550577b0866a19ac058167699d12ec0722cee50af9eab36c0a029fbfaf513164",
    "4cf728a564a359384417e0f2b1a4103856caf29ca7153f167facf48e17fa696f",
)
# Both pre-existing CPU repetitions in route_replay/timings, mixed and repeated IDs.
CONTROLS = {
    "mixed": "7cc3f2178c4c0eabe5092ff902ae5a15c4730ba56591b7f35d64a9ca406d2c70",
    "repeated": "07fc7147033302243193b4cbc5d76dbdd4ee03061fb687431255f9bfe38eef10",
}


@torch.no_grad()
def ordered(ids):
    """Rebuild the binary raw archive and compare before narrowing the native int64 IDs."""
    check(ids.shape == (1, fixture.WIDTH) and ids.dtype == torch.long, "wrong generated route row")
    saved = plan.shortlists(ids, text_vocab=fixture.VOCAB)
    check(
        saved.dtype == torch.int16
        and saved.shape == (1, 512, 16)
        and saved.untyped_storage().nbytes() == fixture.WIDTH,
        "wrong shortlist payload",
    )
    history = table = None
    for i in range(0, fixture.WIDTH, CUT):
        raw = ids[:, i : i + CUT].to(torch.int32).reshape(1, -1, 16)
        history = archive.Pages.append(history, raw)
        start = i // 16
        pos = torch.arange(start, start + CUT // 16, 2, device=ids.device)
        native, table = lexical.lookup(raw, pos, start, table, history, 1, text_vocab=fixture.VOCAB)
        actual = saved[:, i // 32 : (i + CUT) // 32].long()
        check(
            torch.equal(native[..., :16], actual)
            and bool(((actual == -1) | ((actual >= 0) & (actual < pos[None, :, None] - 1))).all()),
            "ordered shortlist mismatch or noncausal rank",
        )
    return saved.cpu().numpy().astype("<i2", copy=False).tobytes()


@torch.no_grad()
def run(rank, device, budget):
    check(
        device.type == "cuda" and device.index == rank and 0 <= rank < 8, "expected assigned H100"
    )
    data = fixture.bundle()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    controls = {}
    for name in CONTROLS:
        budget()
        ids = benchmark.fixture(fixture.WIDTH, name).to(device)
        controls[name] = sha256(ordered(ids)).hexdigest()
    check(controls == CONTROLS, "different CPU and accelerator shortlists")
    h = sha256()
    n = 0
    for k in range(rank, fixture.BATCH * fixture.STEPS, 8):
        budget()
        raw, _ = data.get(k)
        ids = torch.from_numpy(raw).view(1, -1).to(device)
        h.update(ordered(ids))
        n += 1
    torch.cuda.synchronize(device)
    budget()
    check(n == 480 and h.hexdigest() == EXPECTED[rank], "wrong generated CPU reference")
    peak = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    free, total = torch.cuda.mem_get_info(device)
    board = reserved + max(0, total - free - torch.cuda.memory_reserved(device))
    return dict(
        rank=rank,
        rows=n,
        entries=n * 8192,
        sha256=h.hexdigest(),
        controls=controls,
        peak=peak,
        reserved=reserved,
        board=board,
    )
