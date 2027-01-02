"""Generate wrapper and reward hook of the local-sandbox coding example.

    --custom-generate-function-path coding_generate.generate
    --custom-rm-path                coding_generate.reward_func

``generate`` is ``miles.rollout.generate_hub.agentic_tool_call.generate`` with an episode that raised before it was
graded (the sandbox failed, the engine returned an error) marked ``ABORTED``; the generic generate would keep it,
and the reward hook would score it 0. The reward itself is computed inside the episode by
``coding_agent.run_agent`` and stored in ``sample.metadata["reward"]``.
"""

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_hub import agentic_tool_call
from miles.utils.types import Sample


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    output = await agentic_tool_call.generate(input)
    for sample in output.samples if isinstance(output.samples, list) else [output.samples]:
        if "reward" not in sample.metadata:
            sample.status = Sample.Status.ABORTED
    return output


generate.add_arguments = agentic_tool_call.generate.add_arguments


async def reward_func(args, samples: Sample | list[Sample], **kwargs) -> float | list[float]:
    if isinstance(samples, list):
        return [sample.metadata.get("reward", 0.0) for sample in samples]
    return samples.metadata.get("reward", 0.0)
