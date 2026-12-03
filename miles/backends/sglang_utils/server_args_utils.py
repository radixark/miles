import argparse

from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_device

from miles.utils.workers.argv_utils import render_cli_argv

# moe_a2a_backend: models may replace an unset backend (e.g. with DeepEP when EP > 1), so an explicit
# `--moe-a2a-backend none` must reach the argv even though it equals the default
_ALWAYS_RENDER_FIELDS = ("trust_remote_code", "model_path", "host", "port", "device", "moe_a2a_backend")


def server_args_to_argv(server_args_dict: dict) -> list[str]:
    server_args_dict = {**server_args_dict, "device": _explicit_device(server_args_dict.get("device"))}
    return render_cli_argv(
        server_args_dict,
        expected_obj=ServerArgs(**server_args_dict),
        make_parser=_make_cli_parser,
        from_parsed=ServerArgs.from_cli_args,
        always_render_fields=_ALWAYS_RENDER_FIELDS,
    )


def parse_server_args_argv(argv: list[str]) -> ServerArgs:
    return ServerArgs.from_cli_args(_make_cli_parser().parse_args(argv))


def _make_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    return parser


def _explicit_device(device: str | None) -> str:
    return (device or get_device()).split(":")[0]
