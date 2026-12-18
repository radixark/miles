import os
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path


MODULE_ROOT_ENV = {
    "miles": "GITHUB_WORKSPACE",
    "miles_plugins": "GITHUB_WORKSPACE",
    "sglang": "SGLANG_SOURCE_ROOT",
    "megatron.core": "MEGATRON_SOURCE_ROOT",
    "megatron.training": "MEGATRON_SOURCE_ROOT",
}


def main() -> None:
    module_roots = {name: Path(os.environ[root_env]).resolve() for name, root_env in MODULE_ROOT_ENV.items()}
    module_roots["radix_transfer_plugins"] = (
        Path(os.environ["SGLANG_SOURCE_ROOT"]).resolve().parent / "radix_transfer_plugins"
    )
    gpu_delta_root = module_roots["miles"] / "packages" / "miles-gpu-delta"
    if gpu_delta_root.is_dir():
        module_roots["miles_gpu_delta"] = gpu_delta_root
    # A Megatron Bridge override staged on the Megatron-LM tree must shadow the image's Bridge.
    if (module_roots["megatron.core"] / "megatron" / "bridge").is_dir():
        module_roots["megatron.bridge"] = module_roots["megatron.core"]
    for module_name, expected_root in module_roots.items():
        spec = find_spec(module_name)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"cannot resolve {module_name}")
        origin = Path(spec.origin).resolve()
        try:
            origin.relative_to(expected_root)
        except ValueError as exc:
            raise RuntimeError(f"{module_name} resolved to {origin}, expected {expected_root}") from exc
        print(f"{module_name}: {origin}")
    if gpu_delta_root.is_dir():
        entries = list(entry_points(group="sglang.srt.plugins").select(name="miles_gpu_delta"))
        expected_ep = "miles_gpu_delta.receiver.integration:register"
        if [entry.value for entry in entries] != [expected_ep]:
            raise RuntimeError(
                f"sglang.srt.plugins entry point miles_gpu_delta resolved to {[e.value for e in entries]}, "
                f"expected {[expected_ep]}"
            )
        print(f"sglang.srt.plugins[miles_gpu_delta]: {entries[0].value}")


if __name__ == "__main__":
    main()
