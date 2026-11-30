"""Single-turn generation whose response text keeps Ergo's CONTROL pieces.

SGLang's ErgoTokenizer decodes CONTROL ids to empty text even with skip_special_tokens=False, so the engine's
response text has no `<ctrl2>` for the reward to find the answer after. The response is rendered from its token
ids instead, the way the prompt is.
"""

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_hub import single_turn


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    output = await single_turn.generate(input)
    sample = input.sample
    response_tokens = sample.tokens[len(sample.tokens) - sample.response_length :]
    sample.response = input.state.tokenizer._render(response_tokens)
    return output
