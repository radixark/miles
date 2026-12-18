def ergo_model_provider(*args, **kwargs):
    from .model import ergo_model_provider as provider

    return provider(*args, **kwargs)


__all__ = ["ergo_model_provider"]
