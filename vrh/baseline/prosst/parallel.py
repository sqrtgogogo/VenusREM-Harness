"""Order-preserving process map that does not fork a CUDA parent.

``vrh`` calls ``torch.cuda.manual_seed_all`` before ProSST structure tokens
are built, and ``SSTPredictor`` then loads the autoencoder onto CUDA.
A ``fork`` after that inherits the CUDA context and can deadlock the next
vocabulary. ``spawn`` starts a clean interpreter. ``imap`` keeps results in
the same order as the input, which the token writer depends on.
"""

from __future__ import annotations

import os
import sys


def _export_pythonpath() -> None:
    """Give spawned interpreters the parent's import path.

    pytest (and editable installs) often put the repo on ``sys.path`` only.
    Spawned children do not inherit that list unless it is also on
    ``PYTHONPATH``.
    """
    current = [part for part in os.environ.get("PYTHONPATH", "").split(os.pathsep) if part]
    extra = []
    for entry in sys.path:
        if not entry or entry in current or entry in extra:
            continue
        extra.append(entry)
    if extra:
        os.environ["PYTHONPATH"] = os.pathsep.join([*extra, *current])


def _echo(value):
    """Return ``value``. Used to check that spawn imap keeps input order."""
    return value


def iter_spawn_map(func, data, workers: int = 1):
    """Yield ``func(item)`` in input order.

    ``workers <= 1`` stays in-process (no pool), matching the historical
    sequential structure-token build.
    """
    if workers <= 1:
        yield from map(func, data)
        return
    _export_pythonpath()
    import multiprocess

    ctx = multiprocess.get_context("spawn")
    pool = ctx.Pool(processes=int(workers))
    try:
        yield from pool.imap(func, data)
    finally:
        pool.close()
        pool.join()
