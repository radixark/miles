"""Select the ModelExpress refit backend for a Miles weight update."""

from argparse import Namespace


class UpdateWeightFromModelExpress:
    """Resolve the backend class without importing its transport during argument parsing."""

    _backends = {
        "nixl": "miles.backends.training_utils.weight_update.protocols.modelexpress_pull.UpdateWeightFromModelExpressNixl"
    }

    @classmethod
    def protocol_path(cls, args: Namespace) -> str:
        config = args.modelexpress_config
        assert isinstance(config, dict), "--modelexpress-config must be a JSON object"
        backend = config.get("type")
        assert (
            isinstance(backend, str) and backend in cls._backends
        ), f"Invalid --modelexpress-config type {backend!r}. Supported types: {', '.join(cls._backends)}"
        return cls._backends[backend]
