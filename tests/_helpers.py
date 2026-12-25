# -*- coding: utf-8 -*-
"""Small helpers shared by the standalone CARA tests (no pytest required)."""
from __future__ import annotations

import torch

from cara_attention import CaraCodeTable


def make_table(vocab: int = 32, seed: int = 0) -> CaraCodeTable:
    return CaraCodeTable(vocab, seed=seed)


def expect_raises(exc_type, fn, contains=None) -> str:
    """Assert that ``fn()`` raises ``exc_type`` (and that the message contains given tokens)."""
    try:
        fn()
    except exc_type as exc:
        msg = str(exc)
        if contains is not None:
            tokens = [contains] if isinstance(contains, str) else list(contains)
            for token in tokens:
                assert token in msg, f"expected {token!r} in error message, got: {msg!r}"
        return msg
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(
            f"expected {getattr(exc_type, '__name__', exc_type)}, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"expected {getattr(exc_type, '__name__', exc_type)}, but no exception was raised")


def make_inputs(vocab: int = 32, batch: int = 2, length: int = 8, d_model: int = 64,
                seed: int = 123, requires_grad: bool = False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, length, d_model, generator=g)
    if requires_grad:
        x.requires_grad_(True)
    ids = torch.randint(0, vocab, (batch, length), generator=g)
    return x, ids
