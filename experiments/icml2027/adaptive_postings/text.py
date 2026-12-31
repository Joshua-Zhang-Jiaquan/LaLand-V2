"""Native-vs-adaptive suffix comparison with one immutable common prefix."""

import torch

from confirmation_training.binding import bind
from one_index import text

from . import reader

paired = torch.inference_mode()(bind(text.paired.__wrapped__, reader=reader))
