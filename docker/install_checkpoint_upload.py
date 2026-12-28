"""Install ``miles[checkpoint-upload]`` without moving pinned image packages."""

import ast
import importlib.metadata
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement

# unconstrained so older preinstalled copies can reach the floor above; pip keeps satisfied ones
_UNCONSTRAINED = frozenset(
    {
        "boto3",
        "botocore",
        "s3transfer",
        "awscrt",
        "google-cloud-storage",
    }
)


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def checkpoint_upload_requirements(setup_py: Path) -> tuple[str, ...]:
    """Read ``extras_require["checkpoint-upload"]`` from ``setup.py`` without executing it."""
    tree = ast.parse(setup_py.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup":
            for keyword in node.keywords:
                if keyword.arg == "extras_require" and isinstance(keyword.value, ast.Dict):
                    for key_node, value_node in zip(keyword.value.keys, keyword.value.values, strict=True):
                        if isinstance(key_node, ast.Constant) and key_node.value == "checkpoint-upload":
                            return tuple(ast.literal_eval(value_node))
    raise ValueError(f"{setup_py} has no literal extras_require['checkpoint-upload']")


def installed_constraints(
    distributions: Iterable[importlib.metadata.Distribution] | None = None,
) -> list[str]:
    """Return ``name==version`` constraints for every currently installed package outside ``_UNCONSTRAINED``."""
    if distributions is None:
        distributions = importlib.metadata.distributions()

    pinned: dict[str, str] = {}
    for dist in distributions:
        name = (dist.metadata.get("Name") or "").strip() if dist.metadata else ""
        if not name:
            continue
        key = _normalize_name(name)
        if key in _UNCONSTRAINED or key in pinned:
            continue
        version = dist.version
        if not version:
            continue
        spec = f"{name}=={version}"
        try:
            Requirement(spec)
        except InvalidRequirement:
            continue
        pinned[key] = spec
    return sorted(pinned.values())


def install_checkpoint_upload(setup_py: Path) -> None:
    requirements = checkpoint_upload_requirements(setup_py)
    constraints = installed_constraints()
    with tempfile.TemporaryDirectory() as constraint_dir:
        constraints_path = Path(constraint_dir) / "constraints.txt"
        constraints_path.write_text("\n".join(constraints) + "\n")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "-c",
                str(constraints_path),
                *requirements,
            ],
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import boto3, google.cloud.storage, google_crc32c; "
                "from awscrt.checksums import crc64nvme; "
                "assert crc64nvme(b'miles') != 0; "
                "assert google_crc32c.Checksum(b'miles').digest()"
            ),
        ],
        check=True,
    )


if __name__ == "__main__":
    install_checkpoint_upload(Path(sys.argv[1]))
