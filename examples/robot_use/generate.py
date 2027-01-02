"""Keep Miles session collection, but reject incomplete fixed-set evaluations before scoring."""

from functools import wraps

from examples.robot_use.agent import check_evaluation
from miles.rollout.generate_hub.agentic_tool_call import generate as generate_session
from miles.utils.output_store.dropped import record_dropped_samples


@wraps(generate_session)
async def generate(input):
    output = await generate_session(input)
    if not input.evaluation:
        return output
    samples = output.samples if isinstance(output.samples, list) else [output.samples]
    try:
        check_evaluation(input.sample.metadata, samples)
    except RuntimeError:
        record_dropped_samples(samples)
        raise
    return output
