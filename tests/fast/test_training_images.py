import ast
import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_SCRIPT = REPO_ROOT / "docker" / "build.py"
INSTALL_SCRIPT = REPO_ROOT / "docker" / "install-kube-tools.sh"
CHECKPOINT_UPLOAD_SCRIPT = REPO_ROOT / "docker" / "install_checkpoint_upload.py"
DEFAULT_DOCKERFILE = "docker/Dockerfile"
INSTALL_STEP = "install-kube-tools.sh"
CHECKPOINT_UPLOAD_STEP = "install_checkpoint_upload.py"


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


class TestClusterToolsInEveryTrainingImage:
    @pytest.mark.parametrize("dockerfile", training_dockerfiles(), ids=lambda path: path.name)
    def test_the_image_installs_the_kubernetes_clients(self, dockerfile):
        """The workbench installs releases with them and the launcher drives the run with them."""
        assert INSTALL_STEP in dockerfile.read_text(), f"{dockerfile.name} builds an image without kubectl and helm"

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


def _checkpoint_upload_module():
    spec = importlib.util.spec_from_file_location("miles_install_checkpoint_upload", CHECKPOINT_UPLOAD_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _setup_extra_requirements(extra_name: str) -> tuple[str, ...]:
    tree = ast.parse((REPO_ROOT / "setup.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setup":
            for keyword in node.keywords:
                if keyword.arg == "extras_require":
                    extras = ast.literal_eval(keyword.value)
                    return tuple(extras[extra_name])
    raise AssertionError(f"setup.py has no extras_require[{extra_name!r}]")


class TestCheckpointUploadInEveryTrainingImage:
    @pytest.mark.parametrize("dockerfile", training_dockerfiles(), ids=lambda path: path.name)
    def test_the_image_installs_checkpoint_upload_sdks(self, dockerfile):
        """Checkpoint uploads to S3 and GCS must work out of the box in every training image."""
        assert (
            CHECKPOINT_UPLOAD_STEP in dockerfile.read_text()
        ), f"{dockerfile.name} builds an image without {CHECKPOINT_UPLOAD_STEP}"

    def test_the_installer_matches_setup_checkpoint_upload_extra(self):
        """Drifting between setup.py and the Docker installer would ship the wrong cloud SDK floors."""
        assert _checkpoint_upload_module().REQUIREMENTS == _setup_extra_requirements("checkpoint-upload")

    def test_installed_constraints_preserves_pinned_packages_and_drops_invalid_entries(self):
        """Non-PEP-440 system packages, duplicates, or constrained targets would break or stall pip resolution."""
        module = _checkpoint_upload_module()
        distributions = [
            SimpleNamespace(metadata={"Name": "torch"}, version="2.15.0.dev20260818+cu134"),
            SimpleNamespace(metadata={"Name": "opentelemetry-api"}, version="1.45.2"),
            SimpleNamespace(metadata={"Name": "OpenTelemetry_API"}, version="1.40.0"),
            SimpleNamespace(metadata={"Name": "Boto3"}, version="1.35.0"),
            SimpleNamespace(metadata={"Name": "google_cloud_storage"}, version="2.5.0"),
            SimpleNamespace(metadata={"Name": "python-apt"}, version="2.7.7ubuntu4"),
            SimpleNamespace(metadata={"Name": ""}, version="1.0.0"),
        ]
        assert module.installed_constraints(distributions) == [
            "opentelemetry-api==1.45.2",
            "torch==2.15.0.dev20260818+cu134",
        ]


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
