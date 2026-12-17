import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_SCRIPT = REPO_ROOT / "docker" / "build.py"
INSTALL_SCRIPT = REPO_ROOT / "docker" / "install-kube-tools.sh"
DEFAULT_DOCKERFILE = "docker/Dockerfile"
INSTALL_STEP = "install-kube-tools.sh"


def build_module():
    spec = importlib.util.spec_from_file_location("miles_docker_build", BUILD_SCRIPT)
    module = importlib.util.module_from_spec(spec)

    script_dir = str(BUILD_SCRIPT.parent)
    sys.path.insert(0, script_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(script_dir)

    return module


def training_dockerfiles() -> list[Path]:
    paths = {config.get("dockerfile", DEFAULT_DOCKERFILE) for config in build_module().VARIANTS.values()}
    return sorted(REPO_ROOT / path for path in paths)


def _dockerfile_run_commands(dockerfile: Path) -> list[str]:
    commands: list[str] = []
    current: list[str] = []
    for raw_line in dockerfile.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if current or line.upper().startswith("RUN "):
            continued = line.endswith("\\")
            current.append(line[:-1].rstrip() if continued else line)
            if not continued:
                commands.append(" ".join(current))
                current = []
    if current:
        commands.append(" ".join(current))
    return commands


def _installs_apt_package(dockerfile: Path, package: str) -> bool:
    for command in _dockerfile_run_commands(dockerfile):
        for segment in re.split(r"&&|\|\||;", command):
            match = re.search(r"\bapt(?:-get)?\s+install\b(.*)", segment)
            if not match:
                continue
            tokens = match.group(1).split()
            if "--only-upgrade" not in tokens and package in tokens:
                return True
    return False


class TestClusterToolsInEveryTrainingImage:
    @pytest.mark.parametrize("dockerfile", training_dockerfiles(), ids=lambda path: path.name)
    def test_the_image_installs_the_kubernetes_clients(self, dockerfile):
        """The workbench installs releases with them and the launcher drives the run with them."""
        assert INSTALL_STEP in dockerfile.read_text(), f"{dockerfile.name} builds an image without kubectl and helm"

    @pytest.mark.parametrize("dockerfile", training_dockerfiles(), ids=lambda path: path.name)
    def test_the_image_installs_wget(self, dockerfile):
        """Older Ray and KubeRay versions use wget in exec readiness probes."""
        assert _installs_apt_package(dockerfile, "wget"), f"{dockerfile.name} builds an image without wget"

    @pytest.mark.parametrize("dockerfile", training_dockerfiles(), ids=lambda path: path.name)
    def test_the_image_takes_the_shared_step_rather_than_its_own_copy(self, dockerfile):
        """Two hand-copied install blocks drift, and the one that drifts is the one nobody runs locally."""
        text = dockerfile.read_text()

        assert "dl.k8s.io" not in text
        assert "get.helm.sh" not in text

    def test_the_shared_step_pins_both_clients_and_checks_what_it_downloaded(self):
        """An unpinned or unverified client is a silent cluster-wide behaviour change on the next rebuild."""
        script = INSTALL_SCRIPT.read_text()

        assert re.search(r'^KUBECTL_VERSION="v\d+\.\d+\.\d+"$', script, re.MULTILINE)
        assert re.search(r'^HELM_VERSION="v\d+\.\d+\.\d+"$', script, re.MULTILINE)
        assert script.count("sha256sum -c -") == 2

    def test_every_variant_of_the_build_script_is_covered(self):
        """A new variant pointing at a third Dockerfile must not quietly opt out of this check."""
        assert len(training_dockerfiles()) == 4


def _arg_default(dockerfile: str, name: str) -> str:
    match = re.search(rf"^ARG {name}=(\S+)$", (REPO_ROOT / dockerfile).read_text(), re.MULTILINE)
    assert match, f"{dockerfile} has no ARG {name} default"
    return match.group(1)


def test_the_tpu_image_takes_the_cuda_images_torchtitan_and_router():
    """Bumping only docker/Dockerfile would leave the TPU image on the old torchtitan and router build."""
    assert _arg_default("docker/Dockerfile.tpu", "TORCHTITAN_COMMIT") == _arg_default(
        "docker/Dockerfile", "TORCHTITAN_COMMIT"
    )
    assert _arg_default("docker/Dockerfile.tpu", "WHEELS_TAG") == _arg_default("docker/Dockerfile", "WHEELS_TAG_X86")


@pytest.mark.parametrize("variant", list(build_module().VARIANTS))
def test_each_build_variant_stamps_its_own_input_hash(tmp_path, monkeypatch, variant):
    build = build_module()
    assert variant in build.image_inputs.HARDWARE_BY_VARIANT
    hashes = []
    commands = []

    def compute(*, root, variant):
        hashes.append((root, variant))
        return "fixture-hash"

    monkeypatch.setattr(build.image_inputs, "compute", compute)
    monkeypatch.setattr(build, "run", lambda command, dry_run: commands.append(command))
    build.build_and_push(variant, "custom", True, DEFAULT_DOCKERFILE, custom_tag="fixture", context=tmp_path)
    assert hashes == [(tmp_path, variant)]
    assert "miles.image-inputs=fixture-hash" in commands[0]
