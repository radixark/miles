from miles.utils.args.schema import A, Arg, BaseConfig


class TinkerConfig(BaseConfig):
    tinker_lora_groups: list[str] | None = None

    tinker_training_only: A[bool, Arg(help="Start the Tinker gateway and trainer without inference engines")] = False

    tinker_server_host: A[str, Arg()] = "0.0.0.0"
    tinker_server_port: A[int, Arg()] = 10613
    tinker_max_batch_size: A[
        int | None, Arg(help="Maximum datums in one Tinker trainer work unit (default: token budget only)")
    ] = None
    tinker_max_queue_size: A[
        int | None, Arg(help="Maximum pending datums across Tinker model queues (default: unbounded)")
    ] = None
    tinker_base_model: A[
        str | None,
        Arg(help="Model name advertised by the gateway (default: --hf-checkpoint)"),
    ] = None
    tinker_checkpoint_root: A[
        str | None,
        Arg(help="Directory for tinker:// checkpoints (required by serve_tinker.py)"),
    ] = None
    tinker_public_url: A[
        str | None,
        Arg(
            help="URL clients reach the gateway at, e.g. https://gw.example.com/tinker/ behind a TLS or path-prefix "
            "ingress; download URLs are built from it (default: the URL each request arrived at)"
        ),
    ] = None
