"""Only the native 4K F2 prediction for a previously authenticated endpoint recipient."""

import numpy as np
import torch

from cycle_four import model
from donor_65 import score
from donor_65.members import require
from iterative.reader import feedback_enabled
from matched_remote import observation
from short_reader_262.neural import _ordered

LONG, SHORT, TARGETS = 524288, 4096, 256
SIZE = "200m"


def measure(net, ids, *, audit):
    """Return 256 pointer-on NLLs. The caller verifies the F2 endpoint and sets CPU BF16."""
    require(
        type(audit) is bool
        and type(ids) is np.ndarray
        and ids.shape == (LONG,)
        and ids.dtype == np.dtype("<u4")
        and ids.flags.c_contiguous
        and not ids.flags.writeable,
        "expected an immutable 524K recipient",
    )
    require(
        torch.get_num_threads() == 1
        and torch.get_default_device().type == "cpu"
        and torch.is_inference_mode_enabled()
        and torch.is_autocast_enabled("cpu")
        and torch.get_autocast_dtype("cpu") == torch.bfloat16
        and not torch.is_autocast_cache_enabled(),
        "expected one CPU thread and uncached BF16 inference",
    )
    require(
        type(net) is model.previous.Model
        and net.cfg == model.preset("F2", SIZE)
        and type(net.refiner) is model.ResidualReader
        and net.refiner.cfg == net.cfg
        and type(net.copy_head) is model.previous.AlignedHead
        and len(net.encoder) == 1
        and net.encoder[0].window == 256
        and feedback_enabled.get()
        and not any(x.training for x in net.modules())
        and net.bos.device.type == "cpu"
        and all(
            p.device.type == "cpu" and p.dtype == torch.float32
            for p in net.parameters()
        )
        and all(b.device.type == "cpu" for b in net.buffers())
        and ids.max() < net.cfg.text_vocab,
        "expected the frozen CPU F2 reader and valid text IDs",
    )
    # Slice before widening. No tensor, carry or lexical query includes the remote prefix.
    view = torch.from_numpy(ids[-SHORT:].astype(np.int64))[None]
    prefix = net.commit(view[:, :-TARGETS])
    if audit:
        ordered = _ordered(view, net.cfg.text_vocab)
        require(ordered.shape == (1, TARGETS // 32, 2), "incomplete audit addresses")
        # At offset zero the diagnostic checks all eight unforced native page pairs.
        # It also repeats the read after mutating the current and future labels.
        _, losses, _ = observation._primary(net, view, prefix, 0, ordered, True)
    else:
        _, losses, _ = score.read(net, view, prefix)
    require(
        losses.device.type == "cpu"
        and losses.dtype == torch.float32
        and losses.shape == (2, TARGETS)
        and torch.isfinite(losses).all()
        and (losses >= 0).all(),
        "invalid native pointer loss",
    )
    return losses[0].numpy().copy()
