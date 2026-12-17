"""Install ``miles[checkpoint-upload]`` without moving pinned image packages."""

import importlib.metadata
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement

# matches setup.py extras_require["checkpoint-upload"]
REQUIREMENTS = (
    "boto3[crt]>=1.36",
    "google-cloud-storage>=2.7",
)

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


def install_checkpoint_upload() -> None:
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
                *REQUIREMENTS,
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
    install_checkpoint_upload()
