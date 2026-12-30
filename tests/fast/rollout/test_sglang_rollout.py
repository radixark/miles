import asyncio
import logging
from argparse import Namespace
from types import SimpleNamespace

import pytest
from tests.fast.fixtures.args_fixtures import parser_defaults, resolve_parse_boundary_configs

from miles.rollout import sglang_rollout
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.function_registry import function_registry
from miles.utils.lora.utils import LORA_ADAPTER_NAME
from miles.utils.types import RewardSpec, Sample


def _make_generate_args() -> Namespace:
    values = parser_defaults() | dict(
        ci_test=False,
        sglang_router_ip="router",
        sglang_router_port=30000,
        rollout_top_logprobs_num=0,
    )
    return resolve_parse_boundary_configs(Namespace(**values))


class TestTokenSpaceMaxSeqLen:
    async def test_an_expanded_prompt_that_carries_the_sample_past_max_seq_len_is_trimmed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The engine expands <img> (9) into three tokens after max_new_tokens was budgeted from [1, 9, 2]; without
        the cut the sample would reach the trainer longer than --max-seq-len."""
        tokenizer = SimpleNamespace(
            encode=lambda prompt, add_special_tokens: [1, 9, 2], decode=lambda ids, **kwargs: " ".join(map(str, ids))
        )
        monkeypatch.setattr(
            sglang_rollout, "GenerateState", lambda state_args: SimpleNamespace(tokenizer=tokenizer, processor=None)
        )

        async def fake_post(url: str, payload: dict, headers: dict | None = None) -> dict:
            return {
                "text": "5 6 7",
                "prompt_token_ids": [1, 9, 9, 9, 2],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": [(-0.1, 5), (-0.2, 6), (-0.3, 7)],
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                },
            }

        monkeypatch.setattr(sglang_rollout, "post", fake_post)
        args = _make_generate_args()
        args.multimodal_token_space_processing = True
        args.max_seq_len = 6
        sample = Sample(prompt="p", multimodal_inputs={"images": ["/shared/a.png"]})

        await sglang_rollout.generate(args, sample, {"max_new_tokens": 3})

        assert sample.tokens == [1, 9, 9, 9, 2, 5]
        assert sample.response_length == 1
        assert sample.status == Sample.Status.TRUNCATED


class TestGenerateExtraKey:
    def _patch(self, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
        payloads: list[dict] = []
        tokenizer = SimpleNamespace(encode=lambda prompt, add_special_tokens: [1, 2, 3])
        state = SimpleNamespace(tokenizer=tokenizer, processor=None)

        async def fake_post(url: str, payload: dict, headers: dict | None = None) -> dict:
            payloads.append(payload)
            return {"text": "", "meta_info": {"finish_reason": {"type": "stop"}}}

        monkeypatch.setattr(sglang_rollout, "GenerateState", lambda state_args: state)
        monkeypatch.setattr(sglang_rollout, "post", fake_post)
        return payloads

    async def test_a_started_sample_partitions_the_cache_by_its_kv_cache_namespace(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The default generate path sends extra_key the namespace itself for a started sample."""
        payloads = self._patch(monkeypatch)
        sample = Sample(prompt="p", kv_cache_namespace="train:-:7")

        await sglang_rollout.generate(_make_generate_args(), sample, {"max_new_tokens": 4})

        assert [payload["extra_key"] for payload in payloads] == ["train:-:7"]

    async def test_an_unstarted_sample_sends_no_extra_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without a kv_cache_namespace the payload is not partitioned."""
        payloads = self._patch(monkeypatch)

        await sglang_rollout.generate(_make_generate_args(), Sample(prompt="p"), {"max_new_tokens": 4})

        assert len(payloads) == 1
        assert "extra_key" not in payloads[0]

    async def test_lora_routing_preserves_the_kv_cache_namespace(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """LoRA routing keeps the rollout namespace alongside the adapter path."""
        payloads = self._patch(monkeypatch)
        args = _make_generate_args()
        args.lora_rank = 8
        sample = Sample(prompt="p", kv_cache_namespace="train:-:7")

        await sglang_rollout.generate(args, sample, {"max_new_tokens": 4})

        assert [payload["extra_key"] for payload in payloads] == ["train:-:7"]
        assert [payload["lora_path"] for payload in payloads] == [LORA_ADAPTER_NAME]

    @pytest.mark.parametrize("priority", [None, 0])
    async def test_request_priority_reaches_the_payload_only_when_set(
        self, monkeypatch: pytest.MonkeyPatch, priority: int | None
    ) -> None:
        payloads = self._patch(monkeypatch)
        sample = Sample(prompt="p", request_priority=priority)

        await sglang_rollout.generate(_make_generate_args(), sample, {"max_new_tokens": 4})

        assert len(payloads) == 1
        assert payloads[0].get("priority") == priority and ("priority" in payloads[0]) == (priority is not None)


class TestAbort:
    async def test_abort_survives_one_unresponsive_worker_and_finishes_cleanup(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """One failed worker abort still runs the agent hook and drains partial samples."""
        args = Namespace(
            partial_rollout=True,
            sglang_router_ip="router",
            sglang_router_port=30000,
        )
        sample = SimpleNamespace(response="partial", metadata={})
        state = SimpleNamespace(args=args, aborted=False)
        hook_calls: list[Namespace] = []
        posted_urls: list[str] = []
        hook_finished = asyncio.Event()

        async def fake_get(url: str) -> dict[str, list[dict[str, str]]]:
            return {"workers": [{"url": "http://healthy"}, {"url": "http://unresponsive"}]}

        async def fake_post(url: str, payload: dict[str, bool]) -> None:
            posted_urls.append(url)
            if "unresponsive" in url:
                raise ConnectionError("worker cannot answer")

        async def fake_agent_abort_hook(hook_args: Namespace) -> None:
            hook_calls.append(hook_args)
            hook_finished.set()

        async def finish_group() -> list[SimpleNamespace]:
            await hook_finished.wait()
            return [sample]

        state.pendings = {asyncio.create_task(finish_group())}
        await asyncio.sleep(0)
        monkeypatch.setattr(sglang_rollout, "GenerateState", lambda state_args: state)
        monkeypatch.setattr(sglang_rollout, "get", fake_get)
        monkeypatch.setattr(sglang_rollout, "post", fake_post)
        monkeypatch.setattr(sglang_rollout, "call_agent_abort_hook", fake_agent_abort_hook)

        with caplog.at_level(logging.WARNING, logger=sglang_rollout.__name__):
            aborted_groups = await sglang_rollout.abort(args, rollout_id=23)

        assert posted_urls == ["http://healthy/abort_request", "http://unresponsive/abort_request"]
        assert hook_calls == [args]
        assert aborted_groups == [[sample]]
        assert sample.metadata["start_rollout_id"] == 23
        assert "Failed to abort worker at http://unresponsive: worker cannot answer" in caplog.text


class TestGenerationStateReuse:
    def test_changed_configuration_is_rejected_without_replacing_the_active_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A reused generation singleton cannot silently serve a new configuration with stale state."""
        monkeypatch.setattr(sglang_rollout.SingletonMeta, "_instances", {})
        monkeypatch.setattr(sglang_rollout, "load_tokenizer", lambda *args, **kwargs: object())
        monkeypatch.setattr(sglang_rollout, "load_processor", lambda *args, **kwargs: None)
        args = _make_generate_args()
        state = sglang_rollout.GenerateState(args)
        state.remaining_batch_size = 7
        equal_args = Namespace(**vars(args))
        changed_args = Namespace(**(vars(args) | {"rollout_temperature": args.rollout_temperature + 1}))

        assert sglang_rollout.GenerateState(equal_args) is state
        with pytest.raises(AssertionError):
            sglang_rollout.GenerateState(changed_args)

        assert sglang_rollout.GenerateState(args) is state
        assert state.remaining_batch_size == 7
        assert state.sampling_params["temperature"] == args.rollout_temperature


async def test_a_generated_sample_list_is_scored_by_its_spec_custom_rm_path_without_group_rm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A generate function may return a list, whose samples still name their own reward function."""

    async def generate(input: GenerateFnInput) -> GenerateFnOutput:
        return GenerateFnOutput(samples=[Sample(reward_spec=input.sample.reward_spec) for _ in range(2)])

    async def dataset_rm(args, sample, **kwargs) -> float:
        assert isinstance(sample, Sample)
        return 0.9

    state = SimpleNamespace(aborted=False, semaphore=asyncio.Semaphore(1))
    monkeypatch.setattr(sglang_rollout, "GenerateState", lambda state_args: state)
    args = ImmutableNamespace(
        partial_rollout=False,
        mask_offpolicy_in_partial_rollout=False,
        group_rm=False,
        custom_generate_function_path="test.generate",
        custom_rm_path=CustomFunctionConfig(path="test.run_hook"),
        rm_type=None,
    )
    sample = Sample(index=0, reward_spec=RewardSpec(custom_rm_path="test.dataset_rm"))
    with function_registry.temporary("test.generate", generate), function_registry.temporary(
        "test.dataset_rm", dataset_rm
    ):
        samples = await sglang_rollout.generate_and_rm(args, sample, sampling_params={})

    assert [sample.reward for sample in samples] == [0.9, 0.9]
