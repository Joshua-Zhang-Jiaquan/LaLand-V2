"""Paired CPU observation dimensions. No panel or checkpoint access."""

LENGTH = 524288
SHORT = 262144
TARGETS = 256
GUARD = 4096
EXCHANGE = LENGTH - SHORT - GUARD
PAGE_SHIFT = (LENGTH - SHORT) // 16
