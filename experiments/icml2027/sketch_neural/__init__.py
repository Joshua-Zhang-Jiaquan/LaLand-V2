"""One F2 cursor, one full prompt pass and the native emission at every active slot."""

import numpy as np

__all__ = ["Capture"]

PROMPT, LIMIT, BLOCK, ALIGN = 3840, 256, 32, 32


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _fresh(inner):
    _check(inner.position == 0 and inner.state is None and inner.read is None,
           "expected a fresh prepared F2 request")


def _buffer(inner):
    slot = inner.position % BLOCK
    y, c = inner.y, inner.net.cfg
    _check(tuple(y.shape) == (1, 1, BLOCK) and bool((y[..., slot:] == c.mask_id).all())
           and bool((y[..., :slot] >= 0).all()) and bool((y[..., :slot] < c.text_vocab).all()),
           "expected accepted slots followed by masks")
    return slot


def _blocks(ids):
    import torch

    return torch.tensor(ids, dtype=torch.long, device="cpu").reshape(1, PROMPT // BLOCK, BLOCK)


def _bits(hidden, width):
    """Copy only the predictive channels, rounded once to BF16."""
    import torch

    _check(hidden.is_cpu and hidden.dtype in (torch.float32, torch.bfloat16),
           "unexpected hidden tensor")
    leading = hidden[..., :width].detach().to(torch.bfloat16)
    return leading.view(torch.int16).numpy().view(np.uint16).reshape(-1, width).copy(order="C")


class _Tap:
    """Expose an unchanged native call while observing only its active logits input."""

    def __init__(self, inner, slot, width):
        self.net = inner.net
        self.y = inner.y
        self.slot, self.width = slot, width
        self.active = self.bits = None

    def __getattr__(self, name):
        return getattr(self.net, name)

    def denoise(self, y, steps, rot, plan, bank):
        _check(self.active is None and y is self.y and len(bank) == 6
               and tuple(steps.shape) == (1, 1) and int(steps.item()) == 1,
               "unexpected emission denoise")
        result = self.net.denoise(y, steps, rot, plan, bank)
        h = result[0]
        _check(tuple(h.shape) == (1, 1, BLOCK, self.width + ALIGN),
               "missing native alignment channels")
        self.active = h[:, 0, self.slot].data_ptr()
        return result

    def logits(self, h):
        _check(self.bits is None and tuple(h.shape) == (1, self.width + ALIGN)
               and self.active == h.data_ptr(), "wrong active emission slot")
        self.bits = _bits(h, self.width)
        return self.net.logits(h)


class Capture:
    """Wrap one fresh cursor inside its pool.reader() context. The caller owns the context."""

    _width, _vocab = 640, 248070

    def __init__(self, cursor):
        self._cursor = cursor
        self._accepted = 0
        self._ready = self._pending = False
        inner = self._get()
        _fresh(inner)
        c = inner.net.cfg
        _check(not inner.net.training and c.d_model == self._width and
               c.text_vocab == inner.vocab == self._vocab and c.max_seq >= PROMPT + LIMIT
               and c.block_size == BLOCK and c.page_size == 16 and c.mask_id >= c.text_vocab
               and c.decoder == "ar" and c.location == "local" and c.retrieval == "lexical"
               and c.memory == "additive" and c.correction == "surviving" and c.alignment
               and not c.hierarchy and c.rounds == 2 and inner.net.copy_head is not None,
               "unexpected F2 geometry")
        _buffer(inner)

    def _get(self):
        # The pool enforces thread ownership, active inference mode and lifetime.
        inner = self._cursor._get()
        _check(inner.net is self._cursor._owner._replica, "expected unmodified F2 request")
        _check(inner.position == (PROMPT if self._ready else 0) + self._accepted,
               "cursor advanced outside capture")
        return inner

    @property
    def position(self):
        return self._get().position

    @property
    def vocab(self):
        return self._get().vocab

    @property
    def pending(self):
        return self._pending

    def prefill(self, ids):
        """Accept exactly 120 clean blocks. Return pre-emission BF16 bits for every slot."""
        inner = self._get()
        _fresh(inner)
        _buffer(inner)
        ids = np.asarray(ids) if not np.ma.isMaskedArray(ids) else None
        _check(ids is not None and ids.shape == (PROMPT,) and ids.dtype.kind in "iu"
               and ids.min() >= 0 and ids.max() < self._vocab, "invalid clean prompt")
        blocks = _blocks(ids)
        net = inner.net
        rot = net.rotation(blocks, 0)
        plan, bank, _, aux, carry = net.prepare(blocks, rot, False, False, None, seeds=42)
        _check(len(bank) == 6 and aux is None and carry.proposals is None
               and carry.latent is None and carry.keys.size(1) == PROMPT // 16
               and carry.copy_ids.size(1) == PROMPT // 16, "unexpected prompt carry")
        # AR denoise right-shifts clean IDs internally. The plan and bank for
        # each block end before that block. The clean writer supplies only carry.
        h, _, _ = net.denoise(blocks, blocks.new_ones(blocks.shape[:2]), rot, plan, bank)
        _check(tuple(h.shape) == (1, PROMPT // BLOCK, BLOCK, self._width + ALIGN),
               "missing prompt alignment channels")
        bits = _bits(h, self._width)
        _fresh(inner)
        inner.state, inner.position = carry, PROMPT
        self._ready = True
        return bits

    def emit(self):
        """Return the exact native Emission and a (1, 640) snapshot before acceptance."""
        inner = self._get()
        _check(self._ready and not self._pending and self._accepted < LIMIT,
               "emit out of sequence")
        slot = _buffer(inner)
        before = inner.read
        _check((before is None) == (slot == 0), "unexpected read cache")
        tap = _Tap(inner, slot, self._width)
        inner.net = tap
        try:
            emission = self._cursor.emit()
            _check(tap.bits is not None and inner.read is not None and
                   inner.position == PROMPT + self._accepted, "incomplete native emission")
        except BaseException:
            inner.read = before
            raise
        finally:
            inner.net = tap.net
        self._pending = True
        return emission, tap.bits

    def accept(self, token):
        """Append one accepted token. The native cursor commits only at slot 31."""
        inner = self._get()
        _check(self._pending and (type(token) is int or isinstance(token, np.integer))
               and 0 <= token < self._vocab, "expected one accepted text ID after emit")
        slot = inner.position % BLOCK
        previous = inner.state, inner.read, inner.y, inner.position
        try:
            self._cursor.append(int(token))
            _check(inner.position == previous[3] + 1 and
                   (inner.read is None) == (slot == BLOCK - 1), "wrong commit boundary")
        except BaseException:
            inner.state, inner.read, inner.y, inner.position = previous
            inner.y[0, 0, slot] = inner.net.cfg.mask_id
            raise
        self._pending = False
        self._accepted += 1
