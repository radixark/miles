"""Discard failed sandbox trajectories after the native session is collected."""

from examples.experimental.beam_swe.rollout.eval_retry import generate_with_retries
from miles.utils.types import Sample


def apply_sandbox_outcome(samples):
    """Prevent partial tokens from a failed sandbox from reaching reward scoring."""
    for sample in samples:
        # an agent process that died mid-episode leaves no status at all
        if sample.metadata.get("status") != "completed":
            sample.status = Sample.Status.ABORTED
            sample.reward = None


def _samples(output):
    return output.samples if isinstance(output.samples, list) else [output.samples]


async def _generate_episode(input):
    # The native generator needs serving dependencies unavailable to the CPU controller.
    from miles.rollout.generate_hub import agentic_tool_call

    output = await agentic_tool_call.generate(input)
    for sample in _samples(output):
        # the task breaks it on every episode: a retry or an abort would only hide it
        if sample.metadata.get("status") == "contract_violation":
            task = sample.metadata["instance_id"]
            raise RuntimeError(f"OpenEnv broke the verifier contract on {task}: {sample.metadata['error']}")
    return output


async def generate(input):
    output = await generate_with_retries(input, _generate_episode)
    apply_sandbox_outcome(_samples(output))
    return output


def add_arguments(parser):
    # Load the optional serving integration only when constructing its launcher.
    from miles.rollout.generate_hub import agentic_tool_call

    agentic_tool_call.generate.add_arguments(parser)
    parser.add_argument(
        "--swe-eval-max-retries",
        type=int,
        default=2,
        help="Additional attempts for unscored SWE eval episodes; scored failures are never retried.",
    )


generate.add_arguments = add_arguments
