"""Assay-parallel with-VRH scoring.

The structure-token build always uses ``spawn`` because ``vrh`` seeds CUDA
before that step, and a ``fork`` would inherit the CUDA context. Scoring is
the other way around when raw logits are already cached: the pass is pure
CPU (MSA count-matrix mix, CCD, RSA/pLDDT). ``fork`` is then safe and skips
re-importing torch in every worker. If the parent has initialized CUDA, or
the run still has to compute logits on GPU, this module refuses to fork.
"""

from __future__ import annotations

import os
import sys

from vrh.env import first_env, hide_cuda_devices

# Cap so a 128-core host does not spawn one score process per core
# (each process imports torch). Override with --score_workers / the env var.
SCORE_WORKER_CAP = 16
SCORE_WORKERS_ENV = "VRH_SCORE_WORKERS"
_BLAS_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)


def _default_score_workers() -> int:
    cpus = os.cpu_count() or 1
    return max(1, min(int(cpus), SCORE_WORKER_CAP))


def resolve_score_workers(workers=None) -> int:
    """Worker count for the with-VRH scoring loop.

    Explicit argument, then ``VRH_SCORE_WORKERS``, then
    ``min(cpu_count, 16)``. ``0`` and ``1`` run one assay at a time
    (the historical sequential loop).
    """
    if workers is None:
        env = first_env(SCORE_WORKERS_ENV)
        if not env:
            return _default_score_workers()
        workers = env
    try:
        count = int(workers)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{SCORE_WORKERS_ENV} / --score_workers must be an integer "
            f"(0 or 1 = sequential), got {workers!r}"
        ) from exc
    if count < 0:
        raise ValueError(
            f"{SCORE_WORKERS_ENV} / --score_workers must be >= 0 "
            f"(0 or 1 = sequential), got {count}"
        )
    return count


def apply_cpu_only() -> None:
    """Hide CUDA and pin already-imported scoring modules to CPU.

    ``CUDA_VISIBLE_DEVICES`` is cleared so children and any not-yet-started
    CUDA runtime see no GPU. Module-level ``device`` strings are set to
    ``cpu`` so a process that imported torch on a GPU box does not later
    call ``.to("cuda")`` or ``torch.cuda.manual_seed_all``.
    """
    hide_cuda_devices()
    import sys

    for name in ("vrh.cli_run", "vrh.scoring.score_protein"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "device"):
            module.device = "cpu"


def cuda_is_initialized() -> bool:
    """True when this process already owns a CUDA context."""
    try:
        import torch
    except Exception:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_initialized())
    except Exception:
        return False


def resolve_score_start_method(
    *,
    needs_gpu_forward: bool,
    cuda_initialized: bool | None = None,
) -> str:
    """Return ``fork``, ``spawn``, or ``sequential``.

    Pure-CPU reuse (cached logits, CUDA not initialized) uses ``fork``.
    ``--no_cuda`` keeps the parent in that state even when a GPU is
    present, so score workers fork. A parent that has already called into
    CUDA uses ``spawn``, so workers do not inherit that context. The
    structure-token build documents the same deadlock and therefore always
    spawns. A run that still computes logits stays ``sequential``: the
    backbone forward remains in the parent process (on CPU when
    ``--no_cuda`` is set).
    """
    if needs_gpu_forward:
        return "sequential"
    if cuda_initialized is None:
        cuda_initialized = cuda_is_initialized()
    if cuda_initialized:
        return "spawn"
    return "fork"


def pin_score_worker_threads() -> None:
    """Keep BLAS/OpenMP at one thread inside a score worker.

    Many assay processes each running a multi-threaded GEMM oversubscribe
    the machine. Set the env vars (spawn children read them at import) and
    shrink libraries that are already initialized (fork children).
    """
    for name in _BLAS_THREAD_VARS:
        os.environ[name] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass


class VocabTokenizer:
    """Tokenizer surface used by the CPU scoring head.

    ``score_protein`` on a logits-cache hit only needs ``get_vocab``,
    ``vocab_size``, and ``pad_token_id`` (the fast count-matrix path).
    Workers rebuild this from the parent's tokenizer instead of loading
    backbone weights again.
    """

    def __init__(self, vocab, pad_token_id=None, vocab_size=None):
        self._vocab = dict(vocab)
        self.pad_token_id = pad_token_id
        if vocab_size is None:
            vocab_size = (max(self._vocab.values()) + 1) if self._vocab else 0
        self.vocab_size = int(vocab_size)

    def get_vocab(self):
        return dict(self._vocab)


class CpuReuseModel:
    """Stand-in so a ProSST cache hit still sees ``ss_input_ids``.

    ``score_protein`` checks the forward signature before it notices a
    logits cache. The cached tensor is what gets scored; this forward is
    not called on the reuse path.
    """

    def forward(self, input_ids=None, ss_input_ids=None, attention_mask=None, **kwargs):
        raise RuntimeError(
            "CPU-reuse score worker was asked to run a backbone forward"
        )

    def eval(self):
        return self


def _export_pythonpath() -> None:
    """Give spawned interpreters the parent's import path.

    pytest (and editable installs) often put the repo on ``sys.path`` only.
    Spawned children do not inherit that list unless it is also on
    ``PYTHONPATH``. Same requirement as the structure-token build.
    """
    current = [part for part in os.environ.get("PYTHONPATH", "").split(os.pathsep) if part]
    extra = []
    for entry in sys.path:
        if not entry or entry in current or entry in extra:
            continue
        extra.append(entry)
    if extra:
        os.environ["PYTHONPATH"] = os.pathsep.join([*extra, *current])


def _score_worker_init() -> None:
    pin_score_worker_threads()


def iter_score_map(func, data, workers: int, start_method: str):
    """Yield ``func(item)`` in input order.

    ``workers <= 1`` or ``start_method == 'sequential'`` stays in-process.
    Otherwise ``imap(..., chunksize=1)`` so a long assay does not block a
    whole chunk of short ones. ``fork`` or ``spawn`` is chosen by
    :func:`resolve_score_start_method`.
    """
    if workers <= 1 or start_method == "sequential":
        yield from map(func, data)
        return
    if start_method not in {"fork", "spawn"}:
        raise ValueError(
            f"score worker start method must be fork, spawn, or sequential, got {start_method!r}"
        )
    saved = {name: os.environ.get(name) for name in _BLAS_THREAD_VARS}
    for name in _BLAS_THREAD_VARS:
        os.environ[name] = "1"
    try:
        if start_method == "spawn":
            _export_pythonpath()
        import multiprocessing

        ctx = multiprocessing.get_context(start_method)
        pool = ctx.Pool(processes=int(workers), initializer=_score_worker_init)
        try:
            yield from pool.imap(func, data, chunksize=1)
        finally:
            pool.close()
            pool.join()
    finally:
        for name, previous in saved.items():
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous
