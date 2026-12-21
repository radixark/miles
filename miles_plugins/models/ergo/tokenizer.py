"""Ergo's SentencePiece tokenizer with a text form of its CONTROL-token chat framing.

Miles renders a chat prompt to text in the dataset and tokenizes that text again in the rollout. SGLang's
ErgoTokenizer never produces a CONTROL id from text, so here a CONTROL piece spelled out in the text
(``<ctrl0>``) encodes to its id, the way a Hugging Face tokenizer treats its special tokens; every other span
encodes as plain text.
"""

import re
import shutil
from pathlib import Path

from sglang.srt.entrypoints.openai.serving_ergo import encode_messages
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer
from tokenizers import AddedToken


class ErgoTrainTokenizer(ErgoTokenizer):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._control_pieces = {
            self.sp_model.id_to_piece(token_id): token_id
            for token_id in self.all_special_ids
            if self.sp_model.is_control(token_id)
        }
        self._control_pattern = re.compile("(" + "|".join(map(re.escape, self._control_pieces)) + ")")
        self._engine_tokenizer = ErgoTokenizer(*args, **kwargs)
        self.added_tokens_decoder = {
            token_id: AddedToken(piece, special=True) for piece, token_id in self._control_pieces.items()
        }

    def encode(self, text: str, add_special_tokens: bool = False, **_) -> list[int]:
        token_ids = [self.bos_token_id] if add_special_tokens else []
        for index, span in enumerate(self._control_pattern.split(text)):
            if index % 2:
                token_ids.append(self._control_pieces[span])
            elif span:
                token_ids += self.sp_model.encode(span, out_type=int)
        return token_ids

    def save_pretrained(self, save_directory: str) -> None:
        Path(save_directory).mkdir(parents=True, exist_ok=True)
        shutil.copy(self.name_or_path, save_directory)

    def decode(self, token_ids, skip_special_tokens: bool = False, **_) -> str:
        """The inverse of ``encode``: CONTROL ids are spelled as their pieces unless special tokens are skipped."""
        if skip_special_tokens:
            return super().decode(token_ids, skip_special_tokens=True)
        return self._render([token_ids] if isinstance(token_ids, int) else token_ids)

    def apply_chat_template(
        self, messages, *, tokenize: bool = False, add_generation_prompt: bool = True, tools=None, **kwargs
    ):
        kwargs.pop("return_dict", None)
        # SGLang's own tokenizer encodes the messages, so text that spells a CONTROL piece stays text as in the engine.
        token_ids = encode_messages(messages, tokenizer=self._engine_tokenizer, tools=tools, **kwargs)
        if not add_generation_prompt:
            token_ids = self._without_generation_prompt(token_ids)
        return token_ids if tokenize else self._render(token_ids)

    def _without_generation_prompt(self, token_ids: list[int]) -> list[int]:
        """Cut the assistant opener that Ergo's encoder always writes after the last message's close."""
        close_id = self.control_protocol.close_id
        last_close = max(index for index, token_id in enumerate(token_ids) if token_id == close_id)
        return token_ids[: last_close + 1]

    def _render(self, token_ids: list[int]) -> str:
        """CONTROL ids spelled as their pieces, each run between them decoded as text."""
        spans, run = [], []
        for token_id in token_ids:
            if token_id in self._all_special_ids_set and self.sp_model.is_control(token_id):
                spans += [self.sp_model.decode(run), self.sp_model.id_to_piece(token_id)]
                run = []
            else:
                run.append(token_id)
        spans.append(self.sp_model.decode(run))
        return "".join(spans)
