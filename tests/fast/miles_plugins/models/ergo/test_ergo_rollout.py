import asyncio
from types import SimpleNamespace

import pytest
import sentencepiece as spm

# sglang ships Ergo's tokenizer only from the release that adds the model
pytest.importorskip("sglang.srt.tokenizer.ergo_tokenizer")
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer  # noqa: E402

from miles.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward  # noqa: E402
from miles.utils.types import Sample  # noqa: E402
from miles_plugins.models.ergo import rollout  # noqa: E402
from miles_plugins.models.ergo.tokenizer import ErgoTrainTokenizer  # noqa: E402

_CONTROL_PIECES = ["<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>"]


def _train_tokenizer(tmp_path) -> ErgoTrainTokenizer:
    """A character-level stand-in for Ergo's SentencePiece model, with its CONTROL pieces."""
    corpus = [r"So 8 * 9 = 72. The answer is \boxed{72}.", "Assistant User System"] * 20
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus),
        model_prefix=str(tmp_path / "ergo"),
        model_type="char",
        vocab_size=40,
        control_symbols=_CONTROL_PIECES,
        character_coverage=1.0,
        # Ergo's special ids; ErgoTokenizer reads every one of them
        pad_id=0,
        eos_id=1,
        bos_id=2,
        unk_id=3,
    )
    return ErgoTrainTokenizer(str(tmp_path / "ergo.model"))


def test_response_keeps_the_reasoning_close_the_reward_needs(tmp_path, monkeypatch):
    tokenizer = _train_tokenizer(tmp_path)
    ctrl = {piece: tokenizer.sp_model.piece_to_id(piece) for piece in _CONTROL_PIECES}
    prompt_ids = tokenizer.encode("User<ctrl0>8 * 9?<ctrl100>\nAssistant<ctrl0><ctrl1>")
    response_ids = [
        *tokenizer.encode("So 8 * 9 = 72."),
        ctrl["<ctrl2>"],
        *tokenizer.encode(r"The answer is \boxed{72}."),
        ctrl["<ctrl100>"],
    ]
    # what the engine returns: SGLang's ErgoTokenizer decodes CONTROL ids to nothing
    engine_text = ErgoTokenizer.decode(tokenizer, response_ids, skip_special_tokens=False)
    assert "<ctrl2>" not in engine_text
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

    assert sample.response == r"So 8 * 9 = 72.<ctrl2>The answer is \boxed{72}.<ctrl100>"
    assert get_deepscaler_rule_based_reward(sample.response, "72") == 1
