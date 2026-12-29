"""Opt-in inference replay counters. No hooks or changes to the underlying models."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch


def _bytes(*objects):
    """Actual resident tensor storage, deduplicated across aliased views."""
    seen = set()
    amounts = {"host": 0, "device": 0}

    def visit(x):
        if isinstance(x, torch.Tensor):
            store = x.untyped_storage()
            key = (x.device, store.data_ptr())
            if key not in seen:
                seen.add(key)
                amounts["host" if x.device.type == "cpu" else "device"] += store.nbytes()
        elif isinstance(x, (list, tuple)):
            for piece in x:
                visit(piece)

    for value in objects:
        visit(value)
    return amounts


def _peak(m, name, number):
    m[name] = max(m.get(name, 0), int(number))


def _sum(m, name, number):
    m[name] = m.get(name, 0) + int(number)


def _record(m, state, kv, archive, index):
    # "state" covers all held tensors, so the categories are not additive.
    for kind, items in (("state", state), ("kv", kv), ("archive", archive), ("index", index)):
        if items is None:
            continue
        for place, value in _bytes(items).items():
            _peak(m, f"{kind}_{place}_bytes", value)
    if index is not None:
        _peak(m, "index_capacity", index.numel())
        _peak(m, "index_occupied", (index >= 0).sum().item())


def _reads(m, pos, candidates, selected, existing=0, disable=False, *, layers=1, remote=False):
    # A partially consumed AR block reuses its existing selection, but loads
    # layer K/V again. Count the two events separately.
    new = selected[:, existing:]
    _sum(m, "index_queries", new.size(0) * new.size(1))
    _sum(m, "selected_pages", (new >= 0).sum().item())
    if candidates is not None:
        available = (candidates[:, existing:] >= 0).sum(-1)
        _sum(m, "index_candidates", available.sum().item())
        _sum(m, "candidate_misses", ((available == 0) & (pos[existing:] >= 2)).sum().item())
    valid = (
        0
        if disable
        else ((selected >= 0).sum().item() + selected.size(0) * (pos >= 1).sum().item())
    )
    loads = layers * valid
    _sum(m, "cache_hits", 0 if remote else loads)
    _sum(m, "cache_misses", loads if remote else 0)
    _sum(m, "staged_pages", loads if remote else 0)


def _item_bytes(archive):
    sample = archive.chunks[0][0, 0]
    return sample.numel() * sample.element_size()


class _Metered:
    """Small proxy that routes only inference methods through the replay meter."""

    def __init__(self, model, meter):
        self.model = model
        self.meter = {} if meter is None else meter
        self.current = ContextVar("laland_measurement", default=(self.meter, None))

    def __getattr__(self, name):
        return getattr(self.model, name)

    def eval(self):
        self.model.eval()
        return self

    @contextmanager
    def _scope(self, diagnostics, action=None):
        meter, phase = self.current.get()
        if diagnostics is not None:
            meter = diagnostics.get("meter", meter)
        if not isinstance(meter, dict):
            raise TypeError("meter must be a mutable dictionary")
        token = self.current.set((meter, action or phase))
        try:
            yield meter
        finally:
            self.current.reset(token)

    @torch.no_grad()
    def commit(self, ids, state=None, seeds=42, diagnostics=None):
        with self._scope(diagnostics, "commit"):
            if not hasattr(self.cfg, "decoder"):
                return type(self.model).commit(self, ids, state)
            return type(self.model).commit(self, ids, state, seeds=seeds, diagnostics=diagnostics)

    @torch.no_grad()
    def predict(self, *args, diagnostics=None, **kwargs):
        with self._scope(diagnostics, "predict"):
            return type(self.model).predict(self, *args, diagnostics=diagnostics, **kwargs)


class _Controls(_Metered):
    @torch.no_grad()
    def hidden_causal(self, ids, state=None, *, diagnostics=None, **kwargs):
        with self._scope(diagnostics) as m:
            info = {**(diagnostics or {}), "_metered": True}
            hidden, new = self.model.hidden_causal(ids, state, diagnostics=info, **kwargs)
            if diagnostics is not None:
                diagnostics.update({k: v for k, v in info.items() if not k.startswith("_")})
            b, n = ids.shape
            _sum(m, "committed_tokens", b * n)
            _sum(m, "d2h_bytes", 0)
            _sum(m, "h2d_bytes", 0)
            kv = tuple((s.keys, s.values, s.partial_k, s.partial_v) for s in new.layers)
            archive = index = None
            if new.index is not None:
                archive = (kv, new.index.keys, new.index.pending)
                index = new.index.buckets
                prior = 0 if state is None else state.length
                _sum(m, "inserted_pages", 2 * b * (new.length // 32 - prior // 32))
                _reads(m, *info["_reads"], layers=self.cfg.layers)
            _record(m, new, kv, archive, index)
            return hidden, new


class _Block(_Metered):
    @torch.no_grad()
    def prepare(
        self,
        blocks,
        rot,
        ck=False,
        training_labels=True,
        past=None,
        commit_only=False,
        diagnostics=None,
        keep_encoder=0,
        **kwargs,
    ):
        with self._scope(diagnostics) as m:
            info = {
                k: v
                for k, v in (diagnostics or {}).items()
                if k not in ("selected", "regions", "candidates", "shortlist")
            }
            result = self.model.prepare(
                blocks, rot, ck, training_labels, past, commit_only, info, keep_encoder, **kwargs
            )
            if diagnostics is not None:
                diagnostics.update(info)
            b, s, t = blocks.shape
            legacy = not hasattr(self.cfg, "decoder")
            readonly = kwargs.get("read_only", False) or (
                legacy
                and not commit_only
                and (
                    self.current.get()[1] == "predict" or (blocks == self.cfg.mask_id).any().item()
                )
            )
            carry = result if commit_only else result[-1]
            offset = 0 if past is None else past[4].size(1)
            pos = offset + 2 * torch.arange(s, device=blocks.device)
            added = 0 if readonly else b * s * 2
            _sum(m, "inserted_pages", added)
            _sum(m, "committed_tokens", added * 16)
            history = getattr(carry, "history", None)
            factors = None if history is None else history[1]
            copy_ids = getattr(carry, "copy_ids", None)
            copy_read = not commit_only and not legacy and len(result[1]) == 6
            if copy_read:
                _sum(m, "copy_candidates", result[1][5].valid.sum().item())
            remote = (
                not legacy
                and blocks.device.type != "cpu"
                and carry.keys.chunks[0].device.type == "cpu"
            )
            d2h = h2d = 0
            if remote:
                d2h = added * (
                    _item_bytes(carry.keys)
                    + _item_bytes(carry.values)
                    + (0 if factors is None else _item_bytes(factors))
                    + (0 if copy_ids is None else _item_bytes(copy_ids))
                )
            selected = info.get("selected")
            if not commit_only:
                selected = result[2]
            if selected is not None:
                disabled = (
                    info.get("no_sparse", False) or getattr(self.cfg, "retrieval", None) == "none"
                )
                candidates = info.get("candidates")
                if legacy and "regions" in info:
                    coarse = torch.cat(
                        (info["regions"], (pos // 8)[None, :, None].expand(b, -1, -1)), -1
                    )
                    ids = (coarse[..., None] * 8 + torch.arange(8, device=blocks.device)).flatten(2)
                    candidates = ids.masked_fill((ids < 0) | (ids >= pos[None, :, None] - 1), -1)
                _reads(m, pos, candidates, selected, disable=disabled, remote=remote)
                if remote:
                    # The host archive stages all three physical slots even on
                    # early padded blocks. Gate factors load two additional IDs.
                    slots = b * s * 3
                    d2h += slots * 8 * 2
                    h2d += slots * (_item_bytes(carry.keys) + _item_bytes(carry.values))
                    if copy_read and copy_ids is not None:
                        d2h += b * s * 2 * 8
                        h2d += b * s * 2 * _item_bytes(copy_ids)
                    if factors is not None and not disabled and self.cfg.correction == "surviving":
                        d2h += b * s * 2 * 8
                        h2d += b * s * 2 * _item_bytes(factors)
            _sum(m, "d2h_bytes", d2h)
            _sum(m, "h2d_bytes", h2d)
            resident = past if readonly else carry
            if resident is not None:
                saved = getattr(resident, "history", None)
                kv = resident[4:6]
                stored_ids = getattr(resident, "copy_ids", None)
                if stored_ids is not None:
                    for place, amount in _bytes(stored_ids).items():
                        _peak(m, f"copy_id_{place}_bytes", amount)
                archive = (kv, resident[6], None if saved is None else saved[1], stored_ids)
                _record(m, resident, kv, archive, None if legacy else resident.index)
            return result


def instrument(model, meter=None):
    """Wrap an evaluation model for a separate, synchronized accounting replay."""
    if model.training:
        raise ValueError("use an eval-mode model for inference instrumentation")
    wrapper = _Controls if hasattr(model.cfg, "family") else _Block
    return wrapper(model, meter)
