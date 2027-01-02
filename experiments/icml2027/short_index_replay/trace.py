"""Lockstep visible-prefix validation with compact postings passed to the scorer."""
from types import SimpleNamespace

from backoff_state import lookup
from confirmation_training.binding import bind
from short_index import ARRAY_BYTES

from . import memory, require


class Check:
    """One pair of serial readers. No caller or module attributes are changed."""
    def __init__(self, library, counts, n, left=None):
        self.library, self.counts, self.n, self.left = library, counts, n, left
        self.compact = None
        self.visited = []
        labels = ("full", "crop") if left is not None else ("full",)
        for kind in labels:
            for j in (1,2,3):
                counts[f"{kind}_votes_{j}"] += 0
        for name in ("reference_queries", "compact_queries", "scan_checks", "ordered_checks"):
            counts[name] += 0
        if left is not None:
            counts["reference_crops"] += 0

    def index(self, prefix):
        require(self.compact is None and len(prefix)==self.n, "wrong construction")
        self.reference = lookup.Index(prefix)
        self.compact = self.library.index(prefix)
        self.position = self.n
        ref = self.reference
        length = ref.prefix.nbytes + sum(k.nbytes + p.nbytes for k,p,_ in ref.tables)
        require(length == memory(self.n)["reference_arrays"] and ARRAY_BYTES==8388608
                and self.compact.storage_bytes==ARRAY_BYTES+116, "storage mismatch")
        self.counts["build_pairs"] += 1
        self.counts["prefill_ids"] += self.n
        self._cursor()
        return self

    def _cursor(self):
        require(self.position==self.compact.position==self.reference.position, "index drift")
        self.counts["cursor_checks"] += 1
        self.ready = {}
        self.queried = self.cropped = False

    def _agree(self, label, row, reference, origin):
        require(row==reference, "ordered posting mismatch")
        self.counts["compact_queries"] += 1
        self.counts["ordered_checks"] += 1
        for j, part in enumerate(row,1):
            self.counts[f"{label}_votes_{j}"] += len(part)
        self.ready[origin] = row
        return row

    def lookup(self):
        require(not self.queried, "repeated query")
        self.queried = True
        self.original = self.reference.lookup()
        self.counts["reference_queries"] += 1
        return self._agree("full", self.compact.lookup(), self.original, 0)

    def crop(self, row, left):
        require(self.queried and not self.cropped and left==self.left and row==self.original,
                "wrong crop order or boundary")
        self.cropped = True
        self.counts["reference_crops"] += 1
        return self._agree("crop", self.compact.lookup(left), lookup.crop(self.original,left), left)

    def scan(self, visible, origin=0):
        require(origin in self.ready and len(visible)+origin==self.position, "wrong scan")
        result = lookup.scan(visible,origin)
        require(result==self.ready.pop(origin), "independent scan disagrees")
        self.counts["scan_checks"] += 1
        return result

    def append(self, y):
        require(not self.ready and self.cropped==(self.queried and self.left is not None),
                "missing scan or direct crop")
        self.visited.append(self.queried)
        self.counts["closed"] += int(not self.queried)
        self.reference.append(y)
        self.compact.append(y)
        self.counts["appends"] += 1
        self.position += 1
        self._cursor()

    def finish(self, gates):
        require(self.position==self.n+256 and not self.queried and len(gates)==256
                and self.visited==[not row for row in gates], "wrong gate or cursor")

    def close(self):
        if self.compact is not None:
            self.compact.close()


def packed(library, counts, n=524032, left=258048):
    """The registered scorer calls verified twice per recipient, intact then exchanged."""
    def verified(prefix, observed, gates, cut):
        require(cut==left and left>0, "wrong crop")
        role = "intact" if counts["intact"]["build_pairs"]==counts["exchange"]["build_pairs"] else "exchange"
        pair = Check(library,counts[role],n,left)
        try:
            result = bind(lookup.verified, Index=pair.index, crop=pair.crop, scan=pair.scan)(
                prefix, observed, gates, cut)
            pair.finish(gates)
            return result
        finally:
            pair.close()
    return SimpleNamespace(verified=verified)


def ordinary(library, counts):
    from backoff_shared.score import postings

    def checked(ids):
        pair = Check(library,counts["shared"],3840)
        try:
            observed = SimpleNamespace(Index=pair.index, scan=pair.scan)
            exact, short = bind(postings, lookup=observed)(ids)
            pair.finish(exact)
            return exact, short
        finally:
            pair.close()
    return checked
