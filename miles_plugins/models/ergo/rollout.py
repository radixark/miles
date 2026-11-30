"""Single-turn generation whose response text keeps Ergo's CONTROL pieces.

SGLang's ErgoTokenizer decodes CONTROL ids to empty text even with skip_special_tokens=False, so the engine's
response text has no `<ctrl2>` for the reward to find the answer after. The response is rendered from its token
ids instead, the way the prompt is.
"""

import logging

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_hub import single_turn
from miles.rollout.rm_hub.math_utils import extract_answer
from miles.utils.reasoning import extract_after_reasoning

logger = logging.getLogger(__name__)

# the first responses of each kind are logged with what the reward grades, so a format problem shows at once
_NUM_LOGGED_RESPONSES = 2
_num_logged = {False: 0, True: 0}


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    output = await single_turn.generate(input)
    sample = input.sample
    response_tokens = sample.tokens[len(sample.tokens) - sample.response_length :]
    sample.response = input.state.tokenizer._render(response_tokens)
    if _num_logged[input.evaluation] < _NUM_LOGGED_RESPONSES:
        _num_logged[input.evaluation] += 1
        answer = extract_after_reasoning(sample.response)
        logger.info(
            f"Ergo response (evaluation={input.evaluation}, {sample.response_length} tokens, {sample.status.value}): "
            f"...{sample.response[-600:]!r}; after reasoning: {None if answer is None else answer[-200:]!r}; "
            f"boxed: {None if answer is None else extract_answer(answer)!r}; label: {sample.label!r}"
        )
    return output
