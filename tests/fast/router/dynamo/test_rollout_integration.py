import json
from types import SimpleNamespace

import httpx
import pytest
from tests.fast.fixtures.rollout_args_fixtures import make_args

from miles.rollout.base_types import GenerateFnInput
from miles.rollout.generate_hub import multi_turn, single_turn
from miles.utils.types import Sample


def _event(token, count, text, *, terminal=False):
    return {
        "output_ids": [token],
        "text": text,
        "meta_info": {
            "id": "request",
            "completion_tokens": count,
            "prompt_tokens": 1,
            "output_token_logprobs": [[-0.5, token, text]],
            "finish_reason": {"type": "length"} if terminal else None,
        },
    }


@pytest.mark.parametrize("module", [single_turn, multi_turn], ids=["single_turn", "multi_turn"])
@pytest.mark.parametrize("dynamo", [True, False], ids=["dynamo", "ordinary_http"])
async def test_standard_generation_preserves_sample_mapping_and_frontend_headers(monkeypatch, module, dynamo):
    requests = []

    def respond(request):
        requests.append(request)
        if dynamo:
            events = [_event(10, 1, "a"), _event(11, 2, "b", terminal=True)]
            body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)
        result = _event(11, 2, "ab", terminal=True)
        result["output_ids"] = [10, 11]
        result["meta_info"]["output_token_logprobs"] = [[-0.5, 10, "a"], [-0.5, 11, "b"]]
        return httpx.Response(200, json=result)

    args = make_args(
        dynamo_config=SimpleNamespace(request_timeout_seconds=None) if dynamo else None,
        sglang_api_key="engine-key",
        sglang_router_ip="frontend",
        sglang_router_port=8000,
        partial_rollout=False,
    )
    args.generate_max_turns = 1
    args.generate_execute_tool_function_path = None
    args.generate_tool_specs_path = None
    args.generate_tool_call_parser = None
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1])
    state = SimpleNamespace(args=args, processor=None, tokenizer=tokenizer)
    monkeypatch.setattr(module, "compute_routing_headers", lambda *args: {"Authorization": "Bearer gateway-key"})
    if module is multi_turn:
        monkeypatch.setattr(module, "create_tool_call_parser", lambda *args: None)
    sample = Sample(prompt="question")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr("miles.utils.http_utils._rollout_client", lambda: client)
        output = await module.generate(
            GenerateFnInput(state=state, sample=sample, sampling_params={"max_new_tokens": 2}, evaluation=True)
        )

    result = output.samples
    assert result.tokens == [1, 10, 11]
    assert result.response == "ab"
    assert result.rollout_log_probs == [-0.5, -0.5]
    assert result.status is Sample.Status.TRUNCATED
    assert result.response_length == 2
    assert len(requests) == 1
    payload = json.loads(requests[0].content)
    assert payload["return_logprob"] is True
    assert payload.get("stream", False) is dynamo
    assert requests[0].headers["Authorization"] == "Bearer gateway-key"
