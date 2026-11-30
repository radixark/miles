"""Ergo's SentencePiece tokenizer with a text form of its CONTROL-token chat framing.

Miles renders a chat prompt to text in the dataset and tokenizes that text again in the rollout. SGLang's
ErgoTokenizer never produces a CONTROL id from text, so here a CONTROL piece spelled out in the text
(``<ctrl0>``) encodes to its id, the way a Hugging Face tokenizer treats its special tokens; every other span
encodes as plain text.
"""

import re
import shutil
from pathlib import Path

from sglang.srt.entrypoints.openai.encoding_ergo import encode_messages
from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer


class ErgoTrainTokenizer(ErgoTokenizer):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._control_pieces = {
            self.sp_model.id_to_piece(token_id): token_id
            for token_id in self.all_special_ids
            if self.sp_model.is_control(token_id)
        }
        self._control_pattern = re.compile("(" + "|".join(map(re.escape, self._control_pieces)) + ")")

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

    def apply_chat_template(
        self, messages, *, tokenize: bool = False, add_generation_prompt: bool = True, tools=None, **kwargs
    ):
        assert add_generation_prompt, "Ergo's encoder always opens the assistant turn"
        kwargs.pop("return_dict", None)
        token_ids = encode_messages(messages, tokenizer=self, tools=tools, **kwargs)
        return token_ids if tokenize else self._render(token_ids)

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
