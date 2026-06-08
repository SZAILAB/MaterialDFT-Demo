from .types import Backend, BackendExecutionError, BackendRunResult

__all__ = ["Backend", "BackendExecutionError", "BackendRunResult", "create_backend"]


def create_backend(*args, **kwargs):
    from .factory import create_backend as _create_backend

    return _create_backend(*args, **kwargs)
