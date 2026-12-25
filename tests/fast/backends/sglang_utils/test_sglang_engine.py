from __future__ import annotations

import dataclasses
import shlex
import sys

import pytest
from tests.fast.backends.sglang_utils.conftest import make_engine_args, tiny_model_path

pytest.importorskip("sglang")

from miles.backends.sglang_utils import sglang_engine
from miles.backends.sglang_utils.server_args_utils import parse_server_args_argv
from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_engine import _assert_launch_gate_served, compute_engine_launch_cmd
from miles.utils.lora.utils import build_lora_config


def _cmd(
    *,
    worker_type: WorkerType = WorkerType.REGULAR,
    args=None,
    interpreter_prefix: list[str] | None = None,
    addr_overrides: dict | None = None,
    base_gpu_id: int = 0,
    random_seed: int = 0,
    **kwargs,
) -> str:
    addr_and_ports = dict(
        host="10.0.0.1",
        port=30000,
        nccl_port=20031,
        engine_info_bootstrap_port=20033,
        gated_launch_port=20034,
        dist_init_addr="10.0.0.1:20000",
        disaggregation_bootstrap_port=None,
    )
    addr_and_ports.update(addr_overrides or {})
    return compute_engine_launch_cmd(
        args or make_engine_args(),
        interpreter_prefix=interpreter_prefix or [sys.executable],
        node_rank=0,
        worker_type=worker_type,
        base_gpu_id=base_gpu_id,
        sglang_overrides={},
        num_gpus_per_engine=1,
        tp_size=1,
        pp_size=1,
        dist_init_addr=addr_and_ports["dist_init_addr"],
        nccl_port=addr_and_ports["nccl_port"],
        host=addr_and_ports["host"],
        reachable_host=addr_and_ports["host"].strip("[]"),
        port=addr_and_ports["port"],
        disaggregation_bootstrap_port=addr_and_ports["disaggregation_bootstrap_port"],
        engine_info_bootstrap_port=addr_and_ports["engine_info_bootstrap_port"],
        gated_launch_port=addr_and_ports["gated_launch_port"],
        random_seed=random_seed,
        **kwargs,
    )


class TestComputeEngineLaunchCmd:
    def test_the_command_preserves_every_interpreter_prefix_token(self):
        """Every interpreter option stays ordered immediately before the SGLang module invocation."""
        interpreter_prefix = [sys.executable, "-O", "-X", "faulthandler"]

        tokens = shlex.split(_cmd(interpreter_prefix=interpreter_prefix))

        assert tokens[: len(interpreter_prefix) + 2] == [*interpreter_prefix, "-m", "sglang.launch_server"]

    def test_a_cpu_only_controller_renders_the_worker_device(self):
        """A controller without an accelerator still renders a CUDA worker command."""
        parsed = parse_server_args_argv(shlex.split(_cmd())[3:])

        assert parsed.device == "cuda"

    def test_default_device_follows_current_platform(self, monkeypatch):
        """When --sglang-device is unset, the command uses current_platform.device_type instead of hardcoding cuda."""
        monkeypatch.setattr(sglang_engine.current_platform, "device_type", "tpu")
        args = make_engine_args()
        args.sglang.base_args["device"] = None

        parsed = parse_server_args_argv(shlex.split(_cmd(args=args))[3:])

        assert parsed.device == "tpu"

    def test_the_command_launches_sglang_with_the_allocated_addressing(self):
        """The rendered launch_server command carries the addr map."""
        tokens = shlex.split(_cmd())
        assert tokens[:3] == [sys.executable, "-m", "sglang.launch_server"]
        parsed = parse_server_args_argv(tokens[3:])
        assert parsed.host == "10.0.0.1" and parsed.port == 30000
        assert parsed.dist_init_addr == "10.0.0.1:20000"
        assert parsed.gated_launch_port == 20034
        assert parsed.model_path == str(tiny_model_path())

    def test_the_base_gpu_id_reaches_the_server_unchanged_under_a_visibility_mask(self, monkeypatch):
        """Whoever renders the command may see a different set of devices than the engine will."""
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")

        parsed = parse_server_args_argv(shlex.split(_cmd(base_gpu_id=6))[3:])

        assert parsed.base_gpu_id == 6

    def test_a_bracketed_v6_host_is_stripped_for_the_server_but_kept_in_dist_addr(self):
        """sglang binds a bare v6 host while the rendezvous addr stays bracketed."""
        cmd = _cmd(addr_overrides=dict(host="[fd00::2]", port=31007, dist_init_addr="[fd00::1]:15003"))
        parsed = parse_server_args_argv(shlex.split(cmd)[3:])
        assert parsed.host == "fd00::2"
        assert parsed.dist_init_addr == "[fd00::1]:15003"

    def test_a_prefill_command_carries_the_bootstrap_port(self):
        """PD-disaggregation prefill flags survive into the command."""
        cmd = _cmd(worker_type=WorkerType.PREFILL, addr_overrides=dict(disaggregation_bootstrap_port=20090))
        parsed = parse_server_args_argv(shlex.split(cmd)[3:])
        assert parsed.disaggregation_mode == "prefill"
        assert parsed.disaggregation_bootstrap_port == 20090
        assert parsed.load_balance_method == "round_robin"

    def test_a_prefill_command_preserves_an_explicit_load_balance_method(self):
        """An explicit CLI --sglang-load-balance-method overrides prefill's default round_robin."""
        cmd = _cmd(
            worker_type=WorkerType.PREFILL,
            args=make_engine_args(sglang_load_balance_method="total_requests"),
            addr_overrides=dict(disaggregation_bootstrap_port=20090),
        )
        parsed = parse_server_args_argv(shlex.split(cmd)[3:])
        assert parsed.load_balance_method == "total_requests"

    def test_the_command_names_the_seed_its_actor_was_given(self):
        """sglang draws its own seed unless the argv names one, so the seed must survive the rendering."""
        parsed = parse_server_args_argv(shlex.split(_cmd(random_seed=4242))[3:])
        assert parsed.random_seed == 4242

    def test_the_command_carries_the_api_key_from_args(self):
        """--sglang-api-key reaches the server through the generic passthrough."""
        cmd = _cmd(args=make_engine_args(sglang_api_key="secret"))
        parsed = parse_server_args_argv(shlex.split(cmd)[3:])
        assert parsed.api_key == "secret"


class TestLoraTargetModules:
    @pytest.mark.parametrize(
        "adapter_targets",
        [
            [f"model.layers.*.self_attn.{projection}_proj" for projection in ("q", "k", "v")],
            [f"model.layers.*.linear_attn.in_proj_{projection}" for projection in ("qkv", "z", "b", "a")],
            [
                "model.layers.*.linear_attn.in_proj_qkv",
                "model.layers.*.linear_attn.in_proj_z",
                "model.layers.*.linear_attn.in_proj_b",
                "model.layers.*.linear_attn.in_proj_a",
                "model.layers.*.linear_attn.out_proj",
            ],
            "all-linear",
        ],
        ids=["qkv", "gdn", "gdn-output", "inkling"],
    )
    @pytest.mark.parametrize("multi_lora", [False, True], ids=["single", "multi"])
    def test_adapter_selection_reaches_engine_and_sync_config(self, adapter_targets, multi_lora):
        args = make_engine_args(
            lora_rank=16,
            lora_alpha=32,
            lora_dropout=0.0,
            lora_adapter_targets=adapter_targets,
            hf_lora_targets=["model.language_model.layers.*.self_attn.q_proj"],
            multi_lora=multi_lora,
            multi_lora_n_adapters=4,
        )
        targets = parse_server_args_argv(shlex.split(_cmd(args=args))[3:]).lora_target_modules
        assert set(targets) == ({"all"} if adapter_targets == "all-linear" else set(adapter_targets))
        assert build_lora_config(args, target_modules=adapter_targets)["target_modules"] == adapter_targets


@dataclasses.dataclass
class _SglangWithTheGate:
    model_path: str = ""
    gated_launch_port: int = 0


@dataclasses.dataclass
class _SglangWithoutTheGate:
    model_path: str = ""


class TestTheLaunchGateSglangMustServe:
    @staticmethod
    def _pretend_sglang_is(monkeypatch, server_args: type) -> None:
        monkeypatch.setattr(sglang_engine, "ServerArgs", server_args)
        _assert_launch_gate_served.cache_clear()

    def test_an_sglang_that_serves_the_gate_is_accepted(self, monkeypatch) -> None:
        """The run launches every engine through the gate, so the one field it needs is the whole check."""
        self._pretend_sglang_is(monkeypatch, _SglangWithTheGate)

        _assert_launch_gate_served()

    def test_an_sglang_without_the_gate_is_refused(self, monkeypatch) -> None:
        """An sglang serving nothing on that port leaves each cell waiting out its whole activation
        deadline against an engine that is already up, so it has to be refused at spec time."""
        self._pretend_sglang_is(monkeypatch, _SglangWithoutTheGate)

        with pytest.raises(AssertionError, match="--gated-launch-port"):
            _assert_launch_gate_served()


@dataclasses.dataclass
class _RequestWithAllReplayFields:
    text: str = ""
    return_sampling_mask: bool = False
    return_flat_raw_sampling_mask: bool = False
    return_flat_raw_sampling_mask_b64: bool = False
    sampling_logprobs_mode: str | None = None


@dataclasses.dataclass
class _RequestWithInlineFlatMask:
    text: str = ""
    return_sampling_mask: bool = False
    return_flat_raw_sampling_mask: bool = False
    return_flat_raw_sampling_mask_b64: bool = False


@dataclasses.dataclass
class _RequestWithoutFlatMask:
    text: str = ""
    return_sampling_mask: bool = False
    sampling_logprobs_mode: str | None = None


@dataclasses.dataclass
class _RequestWithMaskOnly:
    text: str = ""
    return_sampling_mask: bool = False


@dataclasses.dataclass
class _RequestWithoutSamplingMask:
    text: str = ""


class TestSamplingSupportReplaySglangMustServe:
    @staticmethod
    def _pretend_generate_request_is(monkeypatch, request: type) -> None:
        from sglang.srt.managers import io_struct

        monkeypatch.setattr(io_struct, "GenerateReqInput", request)

    def test_the_installed_sglang_serves_replay(self) -> None:
        """The pinned sglang must pass the check for inline replay and support log-probs."""
        args = make_engine_args(
            use_sampling_support_replay=True,
            use_output_store=False,
            rollout_top_logprobs_num=8,
            rollout_sampling_logprobs_mode="support",
        )
        sglang_engine._assert_sampling_support_replay_served(args)

    @pytest.mark.parametrize(
        ("request_type", "arg_overrides", "missing"),
        [
            pytest.param(
                _RequestWithoutFlatMask,
                {"use_output_store": False},
                "return_flat_raw_sampling_mask, return_flat_raw_sampling_mask_b64",
                id="inline_missing_flat_mask",
            ),
            pytest.param(
                _RequestWithInlineFlatMask,
                {"rollout_top_logprobs_num": 8, "rollout_sampling_logprobs_mode": "support"},
                "sampling_logprobs_mode",
                id="support_logprobs_missing_mode",
            ),
            pytest.param(
                _RequestWithoutSamplingMask,
                {"use_output_store": False},
                "return_sampling_mask, return_flat_raw_sampling_mask, return_flat_raw_sampling_mask_b64",
                id="missing_all_inline_fields",
            ),
            pytest.param(
                _RequestWithoutSamplingMask,
                {"use_output_store": True},
                "return_sampling_mask",
                id="output_store_missing_mask",
            ),
        ],
    )
    def test_a_replay_run_is_refused_at_launch(self, monkeypatch, request_type, arg_overrides, missing) -> None:
        """Without the fields the run would start and fail only when the first rollout comes back."""
        self._pretend_generate_request_is(monkeypatch, request_type)

        with pytest.raises(RuntimeError, match=f"take {missing},"):
            _cmd(args=make_engine_args(use_sampling_support_replay=True, **arg_overrides))

    def test_a_run_without_replay_launches_on_an_older_sglang(self, monkeypatch) -> None:
        self._pretend_generate_request_is(monkeypatch, _RequestWithoutSamplingMask)

        assert "sglang.launch_server" in _cmd(args=make_engine_args(use_sampling_support_replay=False))

    @pytest.mark.parametrize(
        ("request_type", "arg_overrides"),
        [
            pytest.param(
                _RequestWithInlineFlatMask,
                {"use_output_store": False, "rollout_top_logprobs_num": 0},
                id="inline_without_topk_logprobs",
            ),
            pytest.param(
                _RequestWithMaskOnly,
                {"use_output_store": True, "rollout_top_logprobs_num": 0},
                id="output_store_without_topk_logprobs",
            ),
            pytest.param(
                _RequestWithAllReplayFields,
                {
                    "use_output_store": False,
                    "rollout_top_logprobs_num": 8,
                    "rollout_sampling_logprobs_mode": "support",
                },
                id="inline_with_support_logprobs",
            ),
        ],
    )
    def test_a_replay_run_launches_when_sglang_serves_required_fields(
        self, monkeypatch, request_type, arg_overrides
    ) -> None:
        self._pretend_generate_request_is(monkeypatch, request_type)
        if arg_overrides.get("use_output_store"):
            monkeypatch.setattr(sglang_engine, "sglang_output_store_server_args", lambda args, *, local_hostname: {})

        assert "sglang.launch_server" in _cmd(args=make_engine_args(use_sampling_support_replay=True, **arg_overrides))
