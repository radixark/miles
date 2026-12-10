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


async def generate(input):
    # The native generator needs serving dependencies unavailable to the CPU controller.
    from miles.rollout.generate_hub import agentic_tool_call

    output = await generate_with_retries(input, agentic_tool_call.generate)
    samples = output.samples if isinstance(output.samples, list) else [output.samples]
    apply_sandbox_outcome(samples)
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
