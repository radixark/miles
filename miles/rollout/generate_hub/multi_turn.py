"""
Simple multi-turn generation with tool calling.
"""

import argparse
import time
from copy import deepcopy

from miles.ray.rollout.debug_data import records_conversations
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.generate_endpoint_utils import (
    compute_prompt_ids_from_sample,
    compute_request_payload,
    compute_routing_headers,
    truncate_to_max_seq_len,
    update_sample_from_response,
)
from miles.rollout.generate_utils.tool_call_utils import (
    create_tool_call_parser,
    execute_tool_calls,
    update_sample_with_tool_responses,
)
from miles.router.dynamo.api_client import post_generate
from miles.utils.function_registry import load_function
from miles.utils.lifecycle import TrajectoryLifecycle
from miles.utils.routed_experts import num_forwarded_rows


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    # ----------------------- Setup -------------------------

    args = input.args
    sample = deepcopy(input.sample)
    tokenizer = input.state.tokenizer
    assert not args.partial_rollout, "Partial rollout is not supported"

    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"

    execute_tool_function = load_function(args.generate_execute_tool_function_path)

    tool_specs = load_function(args.generate_tool_specs_path)
    tool_call_parser = create_tool_call_parser(tool_specs, args.generate_tool_call_parser)

    # tool-call markup stays inline in the assistant text (what the model emitted)
    record_trajectory = records_conversations(args)
    trajectory = (list(sample.prompt) if isinstance(sample.prompt, list) else []) if record_trajectory else None

    # ----------------------- Initial prompts -------------------------

    prompt_tokens_ids = compute_prompt_ids_from_sample(input.state, sample, tools=tool_specs)

    sample.tokens = prompt_tokens_ids.copy()

    for _turn in range(args.generate_max_turns):
        # ----------------------- Call inference endpoint -------------------------

        payload, halt_status = compute_request_payload(
            args,
            sample.tokens,
            input.sampling_params,
            evaluation=input.evaluation,
            kv_cache_namespace=sample.kv_cache_namespace,
            request_priority=sample.request_priority,
            # padded tool-observation rows are left for this forward to fill
            routed_experts_start_len=num_forwarded_rows(sample.rollout_routed_experts),
        )
        if payload is None:
            sample.status = halt_status
            break

        gen_t0 = time.time()
        headers = compute_routing_headers(args, sample)
        output = await post_generate(args, url, payload, headers=headers)
        sink = None if input.evaluation else TrajectoryLifecycle().sink
        if sink is not None:
            tokens = output.get("meta_info", {}).get("completion_tokens", "")
            sink.gen_span(sample, gen_t0, time.time(), turn=_turn + 1, detail=str(tokens))
        await update_sample_from_response(
            args, sample, payload=payload, output=output, update_loss_mask=True, tokenizer=tokenizer
        )
        if record_trajectory:
            trajectory.append({"role": "assistant", "content": output["text"]})
            sample.metadata["messages"] = list(trajectory)  # snapshot: trajectory keeps growing in later turns

        if output["meta_info"]["finish_reason"]["type"] in ("abort", "length"):
            break

        # ----------------------- Execute tools -------------------------

        _, tool_calls = tool_call_parser.parse_non_stream(output["text"])
        if len(tool_calls) == 0:
            break

        tool_t0 = time.time()
        tool_messages = await execute_tool_calls(tool_calls, execute_tool_function)
        if sink is not None:
            sink.tool_span(sample, tool_t0, time.time(), turn=_turn + 1, detail=f"{len(tool_calls)} calls")
        update_sample_with_tool_responses(sample, tool_messages, tokenizer=tokenizer)
        if record_trajectory:
            trajectory.extend(tool_messages)
            sample.metadata["messages"] = list(trajectory)

        # max_new_tokens bounds only the generated tokens, so a long tool observation can
        # carry the sample past --max-seq-len. Trim it the same way the single-turn path
        # does (sglang_rollout) so the sample never exceeds the limit -- whether the next
        # turn finds no budget or the loop exits here at --generate-max-turns. The helper
        # marks the sample TRUNCATED when it trims; the next turn's budget check then stops.
        truncate_to_max_seq_len(args, sample, tokenizer)

    return GenerateFnOutput(samples=sample)


def _add_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--generate-max-turns", type=int, default=16)
    parser.add_argument("--generate-tool-specs-path", type=str)
    parser.add_argument("--generate-tool-call-parser", type=str)
    parser.add_argument("--generate-execute-tool-function-path", type=str)


generate.add_arguments = _add_arguments
