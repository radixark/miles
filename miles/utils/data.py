import itertools
import json
import logging
import os
import random
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from miles.ray.rollout.train_data_conversion import split_train_data_by_dp
from miles.utils import object_store
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.dp_schedule import TrainParallelConfig
from miles.utils.output_store.trainer_columns import maybe_materialize_store_plans
from miles.utils.pydantic_utils import StrictBaseModel

from .audit_utils.witness.allocator import WitnessInfo

if TYPE_CHECKING:
    from radix_transfer_plugins import OutputStore

    from miles.backends.training_utils.types import TrainStepOutput

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None

from miles.utils import chat_template_utils
from miles.utils.media_refs import materialize_message_media, stored_media_refs
from miles.utils.types import MultimodalTypes, Sample

__all__ = ["Dataset"]

logger = logging.getLogger(__name__)


def read_file(path):
    path, row_slice = _parse_generalized_path(path)
    reader = None

    if not os.path.exists(path):
        raise FileNotFoundError(f"Prompt dataset path '{path}' does not exist.")

    if path.endswith(".jsonl"):

        def jsonl_reader(p):
            with open(p, encoding="utf-8") as f:
                for line_num, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as e:
                        print(f"JSON decode error at line {line_num}: {e}")
                        continue

        reader = jsonl_reader(path)

    elif path.endswith(".parquet"):
        if pq is None:
            raise ImportError("pyarrow is required for parquet support")

        def parquet_reader(p):
            pf = pq.ParquetFile(p)

            for batch in pf.iter_batches():
                yield from batch.to_pylist()

        reader = parquet_reader(path)

    else:
        raise ValueError(f"Unsupported file format: {path}. Supported formats are .jsonl and .parquet.")

    if row_slice is not None:

        logger.info("read_file path=%s applying slice row_slice=%s", path, row_slice)
        reader = itertools.islice(reader, row_slice.start, row_slice.stop, row_slice.step)

    yield from reader


def without_arrow_nulls(message: dict[str, Any]) -> dict[str, Any]:
    """A Parquet row's ``message`` as its JSON row: Arrow gives every message, content part and nested map of a file
    every field any of them has, as null, where a template reads a null as a value (``'image_url' in part``, a null
    ``reasoning_content`` or ``reasoning_effort``). Parquet cannot carry a JSON null apart from an absent field, so
    only a Parquet row's messages pass through this."""
    return {
        key: (
            [_call_without_nulls(call) for call in value]
            if key == "tool_calls" and isinstance(value, list)
            else _without_nulls(value)
        )
        for key, value in message.items()
        if value is not None or key == "content"
    }


def _call_without_nulls(call: Any) -> Any:
    # A call's arguments, flat or under ``function``, are its tool's own values, where a null is one: they pass as is.
    if not isinstance(call, dict):
        return _without_nulls(call)
    clean = {"arguments": lambda value: value, "function": _call_without_nulls}
    return {key: clean.get(key, _without_nulls)(value) for key, value in call.items() if value is not None}


def _without_nulls(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_without_nulls(item) for item in value]
    return value


def _parse_generalized_path(s: str):
    if (m := re.match(r"^(?P<real_path>.*)@\[(?P<start>-?\d*):(?P<end>-?\d*)\]$", s)) is not None:
        path = m.group("real_path")
        start = int(x) if (x := m.group("start")) != "" else None
        end = int(x) if (x := m.group("end")) != "" else None
        return path, slice(start, end)

    return s, None


def filter_long_prompt(origin_samples: list[Sample], tokenizer, processor, max_length: int | None) -> list[Sample]:
    if max_length is None:
        return origin_samples

    if not isinstance(origin_samples[0].prompt, str):
        logger.warning(
            "Skipping max_length check for list prompt. Set apply_chat_template=True to enable length filtering."
        )
        return origin_samples

    if processor:
        # Use processor only for samples with actual multimodal content; use batched tokenizer for text-only.
        text_only = []
        multimodal = []
        for sample in origin_samples:
            if sample.multimodal_inputs and any(v is not None for v in sample.multimodal_inputs.values()):
                multimodal.append(sample)
            else:
                text_only.append(sample)
        filtered_samples = []
        if text_only:
            prompts = [s.prompt for s in text_only]
            input_ids_list = tokenizer(prompts, add_special_tokens=False)["input_ids"]
            for sample, input_ids in zip(text_only, input_ids_list, strict=True):
                if len(input_ids) <= max_length:
                    filtered_samples.append(sample)
        if multimodal:
            from miles.utils.processing_utils import process_vision_info

            for sample in multimodal:
                multimodal_inputs = process_vision_info(sample.prompt, processor)
                processor_output = processor(text=sample.prompt, **multimodal_inputs)
                input_ids = processor_output["input_ids"][0]
                if len(input_ids) <= max_length:
                    filtered_samples.append(sample)
    else:
        prompts = [sample.prompt for sample in origin_samples]
        input_ids_list = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        filtered_samples = [
            sample
            for sample, input_ids in zip(origin_samples, input_ids_list, strict=True)
            if len(input_ids) <= max_length
        ]

    logger.info(f"Filtered {len(origin_samples) - len(filtered_samples)} samples longer than max_length={max_length}.")

    return filtered_samples


def _build_messages(data: dict, prompt_key: str, as_conversation: bool, multimodal_keys: dict = None):
    prompt = data.get(prompt_key)

    if isinstance(prompt, str):
        # If prompt is a string and we don't apply chat template, return the prompt as is.
        if not as_conversation:
            return prompt
        else:
            prompt = [{"role": "user", "content": prompt}]

    if multimodal_keys:
        # Build mapping: placeholder -> (MultimodalType, content_list)
        multimodals = {}
        for type_name, data_key in multimodal_keys.items():
            mt = MultimodalTypes.get(type_name)
            if mt:
                multimodals[mt.placeholder] = (mt, list(data.get(data_key)))

        pattern = "(" + "|".join(re.escape(p) for p in multimodals.keys()) + ")"

        for message in prompt:
            if isinstance(message["content"], str):
                content_list = []
                for segment in re.split(pattern, message["content"]):
                    if not segment:
                        continue
                    if segment in multimodals:
                        mt, content = multimodals[segment]
                        content_list.append({"type": mt.name, mt.name: content.pop(0)})
                    else:
                        content_list.append({"type": "text", "text": segment})
                message["content"] = content_list

            elif isinstance(message["content"], list):
                # TODO: handle more general cases. where message['content'] is a dict and contains multiple types of content.
                # e.g.
                #  "content": [
                #     {
                #         "type": "image",
                #         "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
                #     },
                #     {"type": "text", "text": "Describe this image."},
                # ],
                logger.warning("message['content'] is a list of dicts, no processing will be done.")
                continue
            else:
                raise ValueError(
                    f"Unsupported content type: {type(message['content'])}, expected str or list of dicts"
                )

    return prompt


class Dataset:
    def __init__(
        self,
        path,
        tokenizer,
        processor,
        max_length,
        *,
        prompt_key="text",
        multimodal_keys=None,
        label_key=None,
        tool_key=None,
        metadata_key="metadata",
        seed=42,
        apply_chat_template=False,
        apply_chat_template_kwargs=None,
        media_dir=None,
        inline_media=False,
        token_space_processing=False,
    ):
        origin_samples = []
        parquet = _parse_generalized_path(path)[0].endswith(".parquet")
        for data in read_file(path):
            # Both chat templates and multimodal inputs require conversation format (list of message dicts)
            as_conversation = apply_chat_template or (multimodal_keys is not None)
            prompt = _build_messages(data, prompt_key, as_conversation, multimodal_keys)
            if parquet and isinstance(prompt, list):
                prompt = [without_arrow_nulls(message) for message in prompt]

            metadata = data.get(metadata_key) or {}
            tools = None
            # A Parquet row without the column's tools holds a null.
            if tool_key is not None and data.get(tool_key) is not None:
                tools = data[tool_key]
                if isinstance(tools, str):
                    tools = json.loads(tools)
                elif isinstance(tools, np.ndarray):
                    tools = tools.tolist()
                assert isinstance(tools, list), f"tools must be a list, got {type(tools)} instead"
                metadata["tools"] = tools

            token_space_messages = None
            if token_space_processing and isinstance(prompt, list):
                token_space_messages = materialize_message_media(prompt, media_dir, inline=inline_media)

            if apply_chat_template:
                # A custom template may read a source's own shape (image.path), so it renders the messages as given.
                output_prompt = chat_template_utils.apply_chat_template(
                    prompt,
                    tokenizer=tokenizer,
                    tools=tools,
                    tokenize=False,
                    add_generation_prompt=True,
                    **(apply_chat_template_kwargs or {}),
                )
            else:
                output_prompt = prompt if token_space_messages is None else token_space_messages

            if token_space_messages is not None:
                multimodal_inputs = stored_media_refs(token_space_messages)
            elif processor and isinstance(prompt, list):
                from miles.utils.processing_utils import process_vision_info

                multimodal_inputs = process_vision_info(prompt, processor)
            else:
                multimodal_inputs = None

            origin_samples.append(
                Sample(
                    prompt=output_prompt,
                    label=data[label_key] if label_key is not None else None,
                    metadata=metadata,
                    multimodal_inputs=multimodal_inputs,
                )
            )

        if max_length is not None:
            self.origin_samples = filter_long_prompt(origin_samples, tokenizer, processor, max_length)
        else:
            self.origin_samples = origin_samples

        self.epoch_id = -1
        self.seed = seed
        self.samples = self.origin_samples

    def shuffle(self, new_epoch_id):
        if self.epoch_id == new_epoch_id:
            return

        random.seed(self.seed + new_epoch_id)
        permutation = list(range(len(self.samples)))
        random.shuffle(permutation)
        self.samples = [self.origin_samples[i] for i in permutation]
        self.epoch_id = new_epoch_id

    def __getitem__(self, idx):
        return self.samples[idx]

    def __len__(self):
        return len(self.samples)


def padded_token_count(num_tokens: int, pad_size: int) -> int:
    """The length a packed microbatch of `num_tokens` tokens is padded to (get_batch)."""
    return -(-num_tokens // pad_size) * pad_size


def get_minimum_num_micro_batch_size(total_lengths, max_tokens_per_gpu):
    # use first fit to get the number of micro batches
    batches = []
    for length in total_lengths:
        for i in range(len(batches)):
            if batches[i] + length <= max_tokens_per_gpu:
                batches[i] += length
                break
        else:
            batches.append(length)

    return len(batches)


def process_rollout_data(
    args,
    rollout_data_ref,
    dp_rank: int,
    train_parallel_config: TrainParallelConfig,
    witness_info: WitnessInfo | None,
    *,
    output_store: "OutputStore | None" = None,
) -> tuple[dict, object_store.ObjectStoreGetResult]:
    from miles.ray.rollout.train_data_conversion import process_rollout_data_shard

    store = object_store.get_instance()

    if args.delay_split_train_data_by_dp:
        get_result = store.get(rollout_data_ref)
        raw = get_result.value
        if (x := witness_info) is not None:
            raw = {**raw, "seq_witness_ids": x.witness_ids}
        with SampleOwnershipRecorder.suppress_drop_logging():
            raw = split_train_data_by_dp(args, raw, train_parallel_config=train_parallel_config)
        if args.enable_sample_ownership_checker:
            assert sum(len(shard["tokens"]) for shard in raw) == len(
                get_result.value["tokens"]
            ), "Dropping samples during delayed DP splitting is not supported with the sample ownership checker."
        if witness_info is not None:
            _assert_witness_rows(total_rows=len(get_result.value["tokens"]), shards=raw)
        rollout_data = raw[dp_rank]
    else:
        assert len(rollout_data_ref) == train_parallel_config.dp_size
        assert witness_info is None
        get_result = store.get(rollout_data_ref[dp_rank])
        rollout_data = dict(get_result.value)

    try:
        # In place on this shard's own dict: get_result.value stays as stored.
        maybe_materialize_store_plans(args, rollout_data, store=output_store)
        return process_rollout_data_shard(args, rollout_data), get_result
    except BaseException as e:
        # The caller releases get_result only once it is returned: an FT retry would leak a buffer per attempt.
        get_result.__exit__(type(e), e, e.__traceback__)
        raise


def _assert_witness_rows(*, total_rows: int, shards: list[dict[str, Any]]) -> None:
    kept_rows = sum(len(shard["tokens"]) for shard in shards)
    assert kept_rows == total_rows, (
        f"Witness ids were allocated for every row ({total_rows} rows), but the schedule dropped "
        f"{total_rows - kept_rows} rows; pass --allow-partial-train-step or make the number of distinct "
        "rollout ids a multiple of --global-batch-size."
    )


class RolloutDataPack(StrictBaseModel):
    sample_indices: list[int] | None = None
    data_ref: object_store.StoreObjectRef | list[object_store.StoreObjectRef] | None = None

    @property
    def data_refs(self) -> list[object_store.StoreObjectRef]:
        if (ref := self.data_ref) is None:
            return []
        return ref if isinstance(ref, list) else [ref]


def remove_rollout_data_refs(args, rollout_data_pack: RolloutDataPack) -> None:
    store = object_store.get_instance()
    for ref in rollout_data_pack.data_refs:
        store.remove(ref)


def remove_train_output_refs(train_outputs: Sequence["TrainStepOutput"]) -> None:
    store = object_store.get_instance()
    for train_output in train_outputs:
        if (ref := train_output.values) is not None:
            store.remove(ref)
