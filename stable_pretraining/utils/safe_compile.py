"""``torch.compile`` that goes back to plain PyTorch, with a warning, if it fails."""

import functools
from typing import Callable, Optional

import torch
from loguru import logger as logging


def compile_or_fall_back(
    plain: Callable, name: str, state: Optional[dict] = None, **compile_kwargs
) -> Callable:
    """Compile ``plain``; run it uncompiled from the first failure on.

    Args:
        plain: Function to compile.
        name: What the warning calls it.
        state: Pass the same dict for functions that are alike (e.g. the blocks of one
            model): when one fails, all go back to plain PyTorch, with one warning.
        **compile_kwargs: Forwarded to ``torch.compile``.

    Returns:
        A function with the signature of ``plain``. An error that ``plain`` raises too
        (wrong shapes, out of memory, ...) is not hidden.
    """
    state = {} if state is None else state

    def fall_back(error):
        if not state.get("failed"):
            state["failed"] = True
            reason = (str(error).strip() or type(error).__name__).splitlines()[0]
            logging.warning(
                f"! torch.compile failed for {name}, which now runs uncompiled "
                f"(slower, same results): {reason}"
            )

    try:
        compiled = torch.compile(plain, **compile_kwargs)
    except Exception as error:
        fall_back(error)
        return plain

    @functools.wraps(plain)
    def call(*args, **kwargs):
        if state.get("failed"):
            return plain(*args, **kwargs)
        try:
            return compiled(*args, **kwargs)
        except Exception as error:
            output = plain(*args, **kwargs)
            fall_back(error)
            return output

    return call
