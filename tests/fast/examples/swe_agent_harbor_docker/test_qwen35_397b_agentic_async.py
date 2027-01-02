import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from miles.utils.external_utils.model_args_utils import load_model_args

REPO_ROOT = Path(__file__).resolve().parents[4]
LAUNCHER_PATH = REPO_ROOT / "examples" / "swe-agent-harbor-docker" / "run_qwen35_397b_a17b_agentic_async.py"


def _load_launcher():
    spec = importlib.util.spec_from_file_location("run_qwen35_397b_a17b_agentic_async", LAUNCHER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestQwen35_397BModelArgs:
    def test_loads_expected_architecture_flags(self):
        """Model config must match Qwen3.5-397B-A17B's 60-layer, 512-expert, top-10 MoE layout."""
        args = load_model_args("qwen3.5-397B-A17B")

        for expected in (
            "--spec miles_plugins.models.qwen3_5 get_qwen3_5_spec",
            "--num-layers 60",
            "--hidden-size 4096",
            "--num-attention-heads 32",
            "--num-query-groups 2",
            "--kv-channels 256",
            "--num-experts 512",
            "--moe-router-topk 10",
            "--moe-ffn-hidden-size 1024",
            "--moe-shared-expert-intermediate-size 1024",
            "--vocab-size 248320",
            "--mtp-num-layers 1",
        ):
            assert expected in args


class TestQwen35_397BLauncher:
    def test_default_64_gpu_configuration_validates_and_builds_expected_args(self):
        """Default 8-node (4 trainer + 4 rollout) setup must validate and emit balanced parallelism flags."""
        mod = _load_launcher()
        args = mod.ScriptArgs()
        mod._validate(args)

        rendered = mod._train_args(args)
        assert "--actor-num-nodes 4" in rendered
        assert "--rollout-num-gpus 32" in rendered
        assert "--rollout-num-gpus-per-engine 16" in rendered
        assert "--pipeline-model-parallel-size 2" in rendered
        assert "--expert-model-parallel-size 16" in rendered
        assert "--sglang-ep-size 16" in rendered
        assert "--sglang-speculative-algorithm EAGLE" in rendered
        assert "--sglang-context-length 49152" in rendered
        assert "--tito-model qwen35" in rendered
        assert "--use-session-server v2" in rendered
        assert "--over-sampling-batch-size" not in rendered
        assert "--moe-token-dispatcher-type" not in rendered

    def test_env_defaults_are_evaluated_at_instantiation_time(self, monkeypatch: pytest.MonkeyPatch):
        """Environment variables must be read at instantiation time, not captured at module import time."""
        mod = _load_launcher()
        monkeypatch.setenv("AGENT_SERVER_URL", "http://custom-harbor:12345")
        monkeypatch.setenv("HARBOR_TASKS_DIR", "/custom/tasks")
        monkeypatch.setenv("WANDB_API_KEY", "secret-key-123")

        args = mod.ScriptArgs()
        assert args.agent_server_url == "http://custom-harbor:12345"
        assert args.harbor_tasks_dir == "/custom/tasks"
        assert args.wandb_key == "secret-key-123"

    def test_prepare_only_allows_small_node_count_without_requiring_rollout_nodes(self):
        """Conversion-only runs should validate conversion parallelism without failing disaggregated split checks."""
        mod = _load_launcher()
        args = mod.ScriptArgs(num_nodes=2, train_num_nodes=2, convert_num_nodes=2, prepare_only=True)
        mod._validate(args)
        assert mod._conversion_parallelism(args) == (2, 8)

    def test_optional_flag_toggles_render_expected_cli_args(self):
        """Optional feature flags must toggle their corresponding Miles/SGLang arguments cleanly."""
        mod = _load_launcher()
        args = mod.ScriptArgs(
            save_checkpoints=True,
            save_interval=25,
            load_dir="/ckpts/resume-here",
            enable_spec=False,
            pause_generation_mode="retract",
            update_weight_transfer_mode="p2p",
            use_kl_loss=True,
            use_tis=False,
            check_weight_update_equal=True,
            save_traces_dir="disabled",
            use_prometheus=True,
            prometheus_port=9100,
            extra_args="--eval-interval 5",
        )
        mod._validate(args)
        rendered = mod._train_args(args)

        assert "--load /ckpts/resume-here" in rendered
        assert f"--save {args.run_dir}/ckpt" in rendered
        assert "--save-interval 25" in rendered
        assert "--sglang-speculative-algorithm" not in rendered
        assert "--sglang-remote-instance-weight-loader-start-seed-via-transfer-engine" in rendered
        assert "--use-kl-loss --kl-loss-coef 0.01" in rendered
        assert "--use-tis" not in rendered
        assert "--check-weight-update-equal --check-weight-update-skip-list visual" in rendered
        assert "--dump-details" not in rendered
        assert "--use-prometheus --prometheus-port 9100" in rendered
        assert "--eval-interval 5" in rendered

    def test_execute_redacts_wandb_key_from_stdout_and_invokes_backend(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        """execute() must never print raw W&B secrets to stdout while still passing them to the backend."""
        mod = _load_launcher()
        captured: dict = {}
        fake_backend = SimpleNamespace(execute_train=lambda **kwargs: captured.update(kwargs))
        monkeypatch.setattr(mod.ScriptArgs, "create_backend", lambda _self: fake_backend)

        secret = "wandb-super-secret-token"
        args = mod.ScriptArgs(wandb_key=secret, wandb_team="my-team", skip_prepare=True)
        mod.execute(args)

        stdout = capsys.readouterr().out
        assert secret not in stdout
        assert "--wandb-key <REDACTED>" in stdout
        assert f"--wandb-key {secret}" in captured["train_args"]
        assert "--wandb-team my-team" in captured["train_args"]
        assert "NCCL_NVLS_ENABLE" not in captured["extra_env_vars"]
        assert captured["train_script"] == "train_async.py"
        assert captured["extra_env_vars"]["SGLANG_ENABLE_SPEC_V2"] == "1"

    def test_print_only_modes_do_not_create_backend(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ):
        """print_only must print planned conversion/training args without constructing a backend."""
        mod = _load_launcher()
        create_backend = MagicMock(side_effect=AssertionError("create_backend should not be called in print_only"))
        monkeypatch.setattr(mod.ScriptArgs, "create_backend", create_backend)

        mod.main(prepare_only=True, print_only=True)
        out = capsys.readouterr().out
        assert "convert_checkpoint:" in out
        assert "--pipeline-model-parallel-size 2" in out
        assert "train_args:" not in out

        mod.main(skip_prepare=True, print_only=True)
        out = capsys.readouterr().out
        assert "train_args:" in out
        create_backend.assert_not_called()

    def test_prepare_invokes_convert_checkpoint_with_expected_parallelism(self, monkeypatch: pytest.MonkeyPatch):
        """prepare() must validate and delegate checkpoint conversion with PP=2, EP=8 on 2x8 GPUs."""
        mod = _load_launcher()
        captured: dict = {}
        fake_backend = SimpleNamespace(convert_checkpoint=lambda **kwargs: captured.update(kwargs))
        monkeypatch.setattr(mod.ScriptArgs, "create_backend", lambda _self: fake_backend)

        mod.prepare(mod.ScriptArgs(convert_num_nodes=2))

        assert captured["multinode"] is True
        assert captured["num_nodes"] == 2
        assert "--pipeline-model-parallel-size 2" in captured["extra_args"]
        assert "--expert-model-parallel-size 8" in captured["extra_args"]

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"prepare_only": True, "skip_prepare": True}, "cannot both be True"),
            ({"num_nodes": 4, "train_num_nodes": 4, "skip_prepare": True}, "train_num_nodes"),
            ({"train_num_nodes": 0, "skip_prepare": True}, "train_num_nodes"),
            ({"train_tp": 4, "skip_prepare": True}, "query groups"),
            ({"train_pp": 7, "skip_prepare": True}, "NUM_LAYERS"),
            ({"train_ep": 6, "skip_prepare": True}, "NUM_EXPERTS"),
            ({"train_etp": 3, "skip_prepare": True}, "MOE_FFN_HIDDEN_SIZE"),
            ({"train_pp": 3, "skip_prepare": True}, "TP\\*PP\\*CP"),
            ({"rollout_num_gpus_per_engine": 12, "skip_prepare": True}, "rollout_num_gpus_per_engine"),
            (
                {"num_nodes": 12, "train_num_nodes": 4, "rollout_num_gpus_per_engine": 64, "skip_prepare": True},
                "NUM_ATTENTION_HEADS",
            ),
            (
                {
                    "num_nodes": 8,
                    "train_num_nodes": 4,
                    "num_gpus_per_node": 6,
                    "train_ep": 4,
                    "global_batch_size": 48,
                    "rollout_num_gpus_per_engine": 8,
                    "skip_prepare": True,
                },
                "multi-node rollout_num_gpus_per_engine",
            ),
            (
                {"pause_generation_mode": "in_place", "update_weight_transfer_mode": "p2p", "skip_prepare": True},
                "in_place \\+ p2p",
            ),
            ({"max_seq_len": 40960, "sglang_context_length": 32768, "skip_prepare": True}, "sglang_context_length"),
            ({"sglang_mem_fraction_static": 1.2, "skip_prepare": True}, "sglang_mem_fraction_static"),
            ({"global_batch_size": 128, "skip_prepare": True}, "global_batch_size"),
            ({"global_batch_size": 24, "skip_prepare": True}, "trainer DP"),
            ({"async_max_concurrent_samples": 4, "skip_prepare": True}, "async_max_concurrent_samples"),
            ({"convert_num_nodes": 3, "prepare_only": True}, "conversion parallelism"),
            ({"update_weight_buffer_gb": 0, "skip_prepare": True}, "update_weight_buffer_gb"),
            ({"save_checkpoints": True, "save_interval": 0, "skip_prepare": True}, "save_interval"),
            ({"session_server_workers": 0, "skip_prepare": True}, "session_server_workers"),
            ({"num_rollout": 0, "skip_prepare": True}, "num_rollout"),
            ({"max_tokens_per_gpu": 0, "skip_prepare": True}, "max_tokens_per_gpu"),
            ({"sglang_max_running_requests": 0, "skip_prepare": True}, "sglang_max_running_requests"),
            ({"rollout_health_check_first_wait": -1, "skip_prepare": True}, "rollout_health_check_first_wait"),
            ({"kl_loss_coef": -0.1, "skip_prepare": True}, "kl_loss_coef"),
            ({"use_prometheus": True, "prometheus_port": 70000, "skip_prepare": True}, "prometheus_port"),
        ],
    )
    def test_invalid_configurations_fail_fast_with_clear_error(self, overrides, match):
        """Misconfigured parallelism, memory, or async settings must raise ValueError before launching jobs."""
        mod = _load_launcher()
        args = mod.ScriptArgs(**overrides)
        with pytest.raises(ValueError, match=match):
            mod._validate(args)
