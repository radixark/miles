from pathlib import Path

import pytest

from tools.lint_backend_parity import _violations, main


@pytest.fixture
def scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)

    def scan_source(source: str, *, relative: str = "scripts/run_x.py") -> list[str]:
        path = Path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        return _violations(path)

    return scan_source


class TestTheDriverEnvironment:
    @pytest.mark.parametrize(
        "write",
        [
            'os.environ["CONVERT_KEEP_PP1"] = "1"',
            'os.environ["PATH"] += ":/x"',
            "os.environ.update(NVFP4_ENV)",
            'os.environ.setdefault("AGENT_TRIAL_TIMEOUT", "1200")',
            'os.putenv("A", "1")',
            'environ["A"] = "1"',
            'os.environ |= {"A": "1"}',
        ],
    )
    def test_a_write_is_rejected(self, scan, write: str) -> None:
        """A GPU or multi-node command runs in a pod or on another node, where a write here never arrives."""
        [violation] = scan(f"import os\nfrom os import environ\n{write}\n")
        assert "a write to os.environ reaches only this process" in violation

    @pytest.mark.parametrize(
        "read_or_drop",
        ['os.environ.pop("http_proxy", None)', 'value = os.environ.get("A")', "env = {**os.environ}"],
    )
    def test_reads_and_removals_pass(self, scan, read_or_drop: str) -> None:
        """Dropping a variable leaves the backends where they agree: no pod inherits the driver's env anyway."""
        assert scan(f"import os\n{read_or_drop}\n") == []

    def test_a_reader_named_on_the_statement_exempts_it(self, scan) -> None:
        source = 'import os\nos.environ["MASTER_ADDR"] = ip  # backend-parity-exempt: the Ray backend reads it here\n'
        assert scan(source) == []

    def test_an_exemption_needs_a_reason(self, scan) -> None:
        source = 'import os\nos.environ["MASTER_ADDR"] = ip  # backend-parity-exempt:\n'
        assert len(scan(source)) == 1


class TestThePythonPath:
    @pytest.mark.parametrize(
        "source",
        [
            'extra_env_vars = {"PYTHONPATH": path, "A": "1"}\n',
            'extra_env_vars["PYTHONPATH"] = path\n',
            "extra_env_vars = dict(PYTHONPATH=path)\n",
        ],
    )
    def test_setting_it_in_an_env_is_rejected(self, scan, source: str) -> None:
        """The backend owns the import path, and the Kubernetes chart refuses the variable outright."""
        [violation] = scan(source)
        assert "hand execute_train the tree as extra_python_paths" in violation


class TestMultiNodeCommands:
    @pytest.mark.parametrize(
        "call",
        [
            "backend.exec_command_multi_node(cmd)",
            "backend.exec_command_multi_node(cmd, num_nodes=None)",
            "backend.convert_checkpoint(model_name=m, megatron_model_type=t, num_gpus_per_node=8, multinode=True)",
            "backend.convert_checkpoint(m, t, 8, True)",
            "backend.convert_checkpoint(model_name=m, megatron_model_type=t, num_gpus_per_node=8, multinode=many)",
        ],
    )
    def test_a_call_without_num_nodes_is_rejected(self, scan, call: str) -> None:
        """Ray counts its live nodes; a Kubernetes Job has no nodes to count until it is told."""
        [violation] = scan(f"{call}\n")
        assert "pass num_nodes" in violation

    @pytest.mark.parametrize(
        "call",
        [
            "backend.exec_command_multi_node(cmd, num_nodes=2)",
            "backend.exec_command_multi_node(cmd, False, 2)",
            "backend.exec_command_multi_node(cmd, **options)",
            "backend.convert_checkpoint(m, t, 8, True, 2)",
            "backend.convert_checkpoint(model_name=m, megatron_model_type=t, num_gpus_per_node=8, multinode=False)",
            "backend.convert_checkpoint(model_name=m, megatron_model_type=t, num_gpus_per_node=8)",
        ],
    )
    def test_a_counted_or_single_node_call_passes(self, scan, call: str) -> None:
        assert scan(f"{call}\n") == []


class TestLaunchConfigsInE2eTests:
    @pytest.mark.parametrize(
        "build",
        ["ScriptArgs(model_name=m)", "ExecuteTrainConfig()", "command_utils.ExecuteTrainConfig(namespace=n)"],
    )
    def test_building_one_directly_is_rejected(self, scan, build: str) -> None:
        """A config built in the test keeps the default backend, Ray, whatever backend the run picks."""
        [violation] = scan(f"args = {build}\n", relative="tests/e2e/x/test_x.py")
        assert "build it with from_env" in violation

    def test_building_it_from_the_environment_passes(self, scan) -> None:
        assert scan("args = ScriptArgs.from_env(model_name=m)\n", relative="tests/e2e/x/test_x.py") == []

    def test_a_launcher_may_build_its_own(self, scan) -> None:
        """A launcher's CLI fills the config from the environment before any code here sees it."""
        assert scan("args = ScriptArgs(model_name=m)\n") == []


class TestScanRoots:
    @pytest.mark.parametrize("root", ["scripts", "tests/e2e"])
    def test_every_root_is_scanned(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: str) -> None:
        path = tmp_path / root / "nested" / "run_x.py"
        path.parent.mkdir(parents=True)
        path.write_text('import os\nos.environ["A"] = "1"\n')
        monkeypatch.chdir(tmp_path)

        with pytest.raises(SystemExit, match=rf"{root}/nested/run_x.py:2: a write to os.environ"):
            main()
