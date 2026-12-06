"""Environment lookup with VRH_* first and rem2 / VenusREM2 fallbacks."""

from __future__ import annotations

import os

NO_CUDA_ENV = "VRH_NO_CUDA"
_NO_CUDA_TRUE = {"1", "true", "yes", "on"}


def first_env(*names: str) -> str:
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


def env_requests_no_cuda() -> bool:
    """True when ``VRH_NO_CUDA`` is 1/true/yes/on."""
    return first_env(NO_CUDA_ENV).lower() in _NO_CUDA_TRUE


def argv_requests_no_cuda(argv) -> bool:
    """True when this argv or ``VRH_NO_CUDA`` asks for a CPU-only run."""
    if any(str(item) == "--no_cuda" for item in argv):
        return True
    return env_requests_no_cuda()


def hide_cuda_devices() -> None:
    """Make CUDA invisible to this process and to children it forks or spawns.

    ``CUDA_VISIBLE_DEVICES`` is read when the CUDA runtime first starts, so
    call this before importing torch. An empty value is the same effect as
    hiding every GPU: ``torch.cuda.is_available()`` is false and nothing
    creates a context, so ``torch.cuda.is_initialized()`` stays false.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
