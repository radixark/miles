"""The dapo-math reward on an Ergo answer tokenized by the real Ergo tokenizer (not in CI: the tokenizer is not public).

ERGO_CHECKPOINT=/path/to/ergo-1 python -m pytest tests/manual/models/ergo/test_ergo_reward.py -s
"""

import asyncio
import os
from types import SimpleNamespace

from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

from miles.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward
from miles.utils.processing_utils import load_tokenizer
from miles.utils.types import Sample
from miles_plugins.models.ergo import rollout


def test_reward_grades_the_answer_after_reasoning(monkeypatch):
    checkpoint = os.environ["ERGO_CHECKPOINT"]
    tokenizer = load_tokenizer(checkpoint)
    engine_tokenizer = ErgoTokenizer.from_pretrained(checkpoint)
    protocol = tokenizer.control_protocol

    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 8 * 9? Put the answer in \\boxed{}."}], tokenize=True
    )
    # thinking on: the assistant turn opens inside the reasoning block
    assert prompt_ids[-2:] == [protocol.open_id, protocol.reasoning_open_id]
    response_ids = [
        *tokenizer.encode("8 * 9 is 8 * 10 - 8 = 72."),
        protocol.reasoning_close_id,
        *tokenizer.encode("The answer is \\boxed{72}."),
        protocol.close_id,
    ]

    engine_text = engine_tokenizer.batch_decode([response_ids], skip_special_tokens=False)[0]
    print(f"engine text: {engine_text!r}")
    assert get_deepscaler_rule_based_reward(engine_text, "72") == 0

    async def engine_generate(input):
        input.sample.tokens = prompt_ids + response_ids
        input.sample.response_length = len(response_ids)
        input.sample.response = engine_text
        input.sample.status = Sample.Status.COMPLETED
        return rollout.GenerateFnOutput(samples=input.sample)

    monkeypatch.setattr(rollout.single_turn, "generate", engine_generate)
    sample = Sample(label="72")
    asyncio.run(
        rollout.generate(SimpleNamespace(state=SimpleNamespace(tokenizer=tokenizer), sample=sample, evaluation=False))
    )
    print(f"rollout response: {sample.response!r}")
    assert get_deepscaler_rule_based_reward(sample.response, "72") == 1
    assert get_deepscaler_rule_based_reward(sample.response, "73") == 0
