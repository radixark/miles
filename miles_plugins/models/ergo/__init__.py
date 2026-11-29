def get_ergo_spec(*args, **kwargs):
    from .model import get_ergo_spec as get_spec

    return get_spec(*args, **kwargs)


__all__ = ["get_ergo_spec"]
