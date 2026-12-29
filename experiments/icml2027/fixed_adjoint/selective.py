"""Use an existing grouped reduction for older large chunks only."""

from typing import NamedTuple
import torch

from architecture.archive import Pages
from long_audit.sparse_trial import _Merge, _ReadAliases, _Write, _fetch
from model import gather


class SelectivePages(NamedTuple):
    groups: tuple
    ages: tuple
    threshold: int
    start: int = 0

    size = Pages.size
    token_read = Pages.token_read

    @property
    def chunks(self):
        return tuple(g[0] for g in self.groups)

    @staticmethod
    def append(past, x):
        if (
            x.ndim != 5
            or x.size(3) != 16
            or not x.is_floating_point()
            or x.size(1) == 0
            or x.device.type != "cpu"
        ):
            raise ValueError("expected CPU floating K/V")
        if past is not None and (past.start or type(past) not in (Pages, SelectivePages)):
            raise ValueError("expected a full native or matching prefix")
        if past is None or isinstance(past, Pages):
            threshold = 8 * x.size(1)
            chunks = () if past is None else past.chunks
            groups = [(_Write.apply(v) if v.size(1) >= threshold else v,) for v in chunks]
            ages = [1] * len(groups)
        else:
            threshold = past.threshold
            groups = [g[1:] if g[0].size(1) >= threshold else g for g in past.groups]
            ages = list(past.ages)
        life = 1
        if x.size(1) >= threshold:
            x = _Write.apply(x)
        while groups and groups[-1][-1].size(1).bit_length() <= x.size(1).bit_length():
            old = groups.pop()[-1]
            life += ages.pop()
            if max(x.size(1), old.size(1)) >= threshold:
                y = old if old.size(1) >= threshold else _Write.apply(old)
                z = x if x.size(1) >= threshold else _Write.apply(x)
                x = _Merge.apply(y, z)
            else:
                x = torch.cat((old, x), 1)
                if x.size(1) >= threshold:
                    x = _Write.apply(x)
        groups.append((x,))
        ages.append(life)
        for i, g in enumerate(groups):
            if len(g) == 1 and g[0].size(1) >= threshold:
                groups[i] = _ReadAliases.apply(g[0], ages[i])
        return SelectivePages(tuple(groups), tuple(ages), threshold)

    def fetch(self, ids):
        pieces = self.chunks
        wide = tuple(x for x in pieces if x.size(1) >= self.threshold)
        if not wide:
            return Pages(pieces).fetch(ids)
        # Descending chunk sizes put all routed adjoints on one leading prefix.
        output = _fetch(ids, wide)
        offset = sum(x.size(1) for x in wide)
        for x in pieces[len(wide) :]:
            local = ids - offset
            ok = (local >= 0) & (local < x.size(1))
            data = gather(x, local.clamp(0, x.size(1) - 1))
            output = torch.where(ok[..., None, None, None], data, output)
            offset += x.size(1)
        return output
