import argparse
import json
from typing import Any, Literal

from miles.backends.training_utils.weight_update.protocol_registry import WEIGHT_TRANSFER_MODES
from miles.utils.args.custom_function import CustomFunctionConfig
from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.object_store_config import ObjectStoreBackend


# rollout
class RolloutRelatedConfig(BaseConfig):
    custom_agent_function_path: A[CustomFunctionConfig | None, Arg()] = None
    # agent functions --rollout-data-yaml-config datasets name, resolved at startup; abort fans out to them
    rollout_dataset_agent_functions: list[CustomFunctionConfig] = []
    use_sampling_support_replay: bool
    rollout_sampling_logprobs_mode: Literal["selected", "support"]
    rollout_top_logprobs_num: A[int, Arg()] = 0

    hf_checkpoint: A[
        str | None,
        Arg(
            help=(
                "The huggingface checkpoint of the trained model. "
                "This is used to initialize sglang and also provide the tokenizer. "
                "Weight synchronization replaces startup weights with the loaded trainer weights before the first rollout. "
                "Disk-delta uses this checkpoint as the common baseline for the initial delta."
            )
        ),
    ] = None
    model_name: A[
        str | None,
        Arg(
            help=(
                "The name of the model, this is used to convert the megatron weights into huggingface format. "
                "If not set, we will use `type(load_hf_config(args.hf_checkpoint)).__name__.lower()` as model_name. "
                "Also, sometimes this will help alleviate the bug that transformers cannot find certain model."
            )
        ),
    ] = None
    rollout_function_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "Path to the rollout generation function. "
                "Use this to create your own custom rollout function and set this to its path. "
                "The function is called as `fn(args, rollout_id, data_source, evaluation=evaluation)`, "
                "so its signature should be "
                "`def generate_rollout(args, rollout_id, data_source, evaluation=False) "
                "-> RolloutFnTrainOutput | RolloutFnEvalOutput` "
                "(see `miles.rollout.inference_rollout.inference_rollout_common.InferenceRolloutFn` "
                "for the default class-based implementation). "
                "Within each output sample, set at least `tokens`, `response_length`, `reward`, "
                "and `truncated`."
            ),
        ),
    ] = None
    fully_async: A[
        bool,
        Arg(
            help=(
                "Run fully async rollout: a persistent worker keeps generating while the trainer "
                "drains completed groups. Selects `FullyAsyncRolloutFn` as the rollout function; "
                "evaluation keeps the standard rollout function, which fully async does not serve. "
                "Requires train_async.py."
            )
        ),
    ] = False
    # Sampling values reach the engine per request only: the built-in generate path sends them
    # itself and the session server fills fields an agent omits from its session's defaults.
    # They are never engine launch arguments: an engine shared by rollout and eval has no single default.
    rollout_temperature: A[
        float,
        Arg(help="the temperature for the inference engine during rollout."),
    ] = 1.0
    rollout_top_p: A[
        float,
        Arg(
            help=(
                "the top-p for the inference engine during rollout. Values below 1 enable "
                "sampling-support replay and require a positive --rollout-top-k."
            )
        ),
    ] = 1.0
    rollout_top_k: A[
        int,
        Arg(
            help=(
                "the top-k for the inference engine during rollout. Positive values enable "
                "sampling-support replay. SGLang's --sampling-mask-max-tokens is the physical "
                "returned-support limit because cutoff ties can retain more than top-k tokens."
            )
        ),
    ] = -1
    rollout_max_response_len: A[
        int | None,
        Arg(
            help=(
                "The maximum length of the response for the inference engine during rollout. "
                "It is basically `max_tokens` in sglang."
            )
        ),
    ] = None
    object_store_backend: A[
        str,
        Arg(
            choices=tuple(backend.value for backend in ObjectStoreBackend),
            help="Backend of the object store used to pass data (e.g. rollout data) between processes.",
        ),
    ] = "ray"
    mooncake_store_init_kwargs: A[
        Any,
        Arg(
            type_parser=json.loads,
            help="JSON kwargs used to initialize MooncakeDistributedStore for rollout transfer.",
        ),
    ] = None
    mooncake_replica_num: A[
        int,
        Arg(help="Number of Mooncake memory replicas for each stored object."),
    ] = 1
    use_output_store: A[
        bool,
        Arg(
            help=(
                "Have SGLang put the routed experts, indexer top-k and sampling mask of training responses in the "
                "run's Mooncake and return a ref instead of the arrays; the trainer reads them back, and the "
                "objects are deleted once nothing can read them. Requires --object-store-backend mooncake."
            )
        ),
    ] = False
    # Fits a 32k-token DeepSeek-V3.2 response with indexer top-k (about 15.3 GiB).
    output_store_local_buffer_size: A[
        str,
        Arg(
            help=(
                "Local buffer of every SGLang engine writing the output store, in bytes or as a string such as "
                "'16gb'. An engine puts all stored arrays of a response through it at once, so it must hold one "
                "response's routed experts, indexer top-k and sampling mask together. With RDMA, each engine pins "
                "the whole buffer in host memory when it starts. Train workers read straight into their own arrays "
                "and register none."
            )
        ),
    ] = "16gb"

    # partial rollout
    async_unused_samples_handler: A[
        str,
        Arg(
            choices=["retry", "drop"],
            help=(
                "What to do with a finished group fully async mode does not train on "
                "(aborted, or beyond --max-weight-staleness): drop "
                "(default) discards the group; retry recycles its prompts into the data "
                "source for regeneration. Groups rejected by "
                "--dynamic-sampling-filter-path are always dropped."
            ),
        ),
    ] = "drop"
    custom_generate_function_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "Only substitue the `def generate(args, sample, sampling_params)` function within the example rollout function. "
                "This should be useful if you need to implement some special rollout logic, e.g. multi-turn, function calling."
            ),
        ),
    ] = None

    # update weight
    rollout_routed_expert_format: A[
        str | None,
        Arg(
            choices=["mxfp8", "mxfp4"],
            help=(
                "Format of the routed experts in a rollout model whose other weights are block-wise FP8. "
                "Online updates encode the routed experts in this format instead of block-wise FP8."
            ),
        ),
    ] = None
    update_weight_buffer_size: A[
        int,
        Arg(
            help=(
                "buffer size for update weight, in bytes. "
                "This is used for updating weights by batch and should be useful for MoE models."
            )
        ),
    ] = (
        512 * 1024**2
    )
    update_weights_interval: A[int, Arg(help="Interval for updating the weights")] = 1
    pause_generation_mode: A[
        str,
        Arg(
            choices=["abort", "retract", "in_place"],
            help=(
                "How SGLang pauses in-flight requests during weight updates. "
                "'abort' immediately terminates all requests (previous default). "
                "'retract' moves running requests back to the waiting queue and "
                "recomputes KV cache after update. "
                "'in_place' freezes requests and resumes with existing KV cache."
            ),
        ),
    ] = "retract"
    keep_old_actor: A[bool, Arg(help="Whether to keep the rollout model on training process")] = False

    rollout_data_postprocess_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "The called after we have all the rollout data including log_probs. "
                "It may be helpful for updating loss mask."
            ),
        ),
    ] = None
    pin_rollout_manager_to_head: A[
        bool,
        Arg(
            help=(
                "Pin the RolloutExecutor, the co-located router process, and the session servers to the "
                "Ray head node. "
                "Useful in K8s where the head pod has a stable Service address so that "
                "external agent environments can reliably reach the router."
            )
        ),
    ] = False
    rollout_external_engine_addrs: A[
        list[str] | None,
        Arg(
            type_parser=str,
            nargs="+",
            help=(
                "Static addresses of externally launched SGLang engines, one per engine cell "
                "(the node-0 engine url for multi-node engines). Each entry is host:port or "
                "http://host:port. Setting this implies external rollout: Miles launches no "
                "engines and discovers the topology from each engine's /server_info."
            ),
        ),
    ] = None
    rollout_external_router_pd: A[
        bool,
        Arg(
            help=(
                "Launch the router in PD-disaggregation mode for external rollout engines. "
                "Internally launched engines infer this from the sglang config, but the router "
                "starts before external engines are discovered, so a PD external fleet must "
                "declare it here."
            )
        ),
    ] = False
    rollout_external_engine_discovery_timeout: A[
        float,
        Arg(
            help=(
                "Seconds to wait for each external engine's /server_info (with --rollout-external-engine-addrs), "
                "capped by the 3600 s init() RPC under --worker-comm-backend rpc."
            )
        ),
    ] = 600.0
    custom_inference_engine_provider_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "Import path of a callable(args, *, capability) returning the BaseWorkerProvider "
                "that reports the inference engine cells. Setting this implies external rollout. "
                "When unset it is filled in automatically: the static discovery provider with "
                "--rollout-external-engine-addrs, the backend's own provider otherwise."
            ),
        ),
    ] = None
    update_weight_transfer_mode: A[
        str,
        Arg(
            type_parser=None,
            choices=list(WEIGHT_TRANSFER_MODES),
            help=(
                "The method to transfer weights to remote rollout engines during update weight. "
                "'disk-delta' diffs each sync against a CPU snapshot of the previous one and publishes "
                "only the changed bytes to --update-weight-disk-dir; each engine's /pull_weights applies "
                "them into a host-local checkpoint that the engine reloads from. "
                "'ici' sends each bucket device to device over the ICI links of a TPU slice the trainer "
                "shares with its engines (MILES_TPU_SHARED_SLICE on the trainer, SGLANG_TPU_SHARED_SLICE "
                "on the engine). "
                "'tpu-sync' transfers local FSDP/EP shards over DCN via google/tpu-sync (Raiden) to "
                "independent multi-slice sglang-torchtpu engines through /plugin_weight_update. "
                "'tpu-delta' transfers lossless BF16-to-BF16 gap-byteplane + zstd-1 deltas over direct TCP "
                "to host-mirror sglang-torchtpu receivers through /plugin_weight_update. "
                "'http-lora' is LoRA-only: rank 0 hands the adapter to each engine's LoRA load route over "
                "HTTP (see --http-lora-ship), so the trainer and the engines need not share a vendor, an "
                "interconnect, or a host. "
                "'custom' runs the protocol class named by --custom-weight-transfer-protocol-path."
            ),
        ),
    ] = "broadcast"
    custom_weight_transfer_protocol_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "Import path of a WeightTransferProtocol subclass that moves weights to non-colocated "
                "rollout engines, for --update-weight-transfer-mode custom. The class may declare its own "
                "CLI arguments with ``config_class`` and reject unsupported combinations in ``validate_args``."
            ),
        ),
    ] = None
    http_lora_ship: A[
        str,
        Arg(
            type_parser=None,
            choices=["path", "tensors"],
            help=(
                "How http-lora hands the adapter to the engines. 'tensors' (default): stream the "
                "adapter through the engine's weight-update session (register_lora_adapter, "
                "update_weights_from_tensor, end_weight_update), one copy per engine that the "
                "engine shares across its TP ranks, so the engines need nothing but an HTTP port "
                "and each version is installed in place; --update-weight-disk-dir is not used. "
                "'path': write a versioned PEFT directory under --update-weight-disk-dir and POST "
                "its path to load_lora_adapter with upsert (sglang-miles); the directory must be "
                "visible to the engine hosts, or --custom-update-weight-post-write-path copies it "
                "there. --check-lora-weight-equal needs 'tensors'."
            ),
        ),
    ] = "tensors"
    update_weight_disk_dir: A[
        str | None,
        Arg(
            help=(
                "Filesystem directory disk-delta weight sync publishes to: one delta directory "
                "(changed tensors only) per sync, written by the trainer and read by every "
                "rollout host. Required for --update-weight-transfer-mode=disk-delta, and the "
                "adapter staging directory of --http-lora-ship path."
            )
        ),
    ] = None
    update_weight_disk_reload_wave: A[
        int | None,
        Arg(
            help=(
                "How many rollout engines reload a disk-delta sync at once; all of them when unset. Each engine "
                "stages its shard of the new weights in host memory while it reloads, so engines sharing a host "
                "can reload in smaller waves to bound that host's peak memory."
            )
        ),
    ] = None
    update_weight_local_checkpoint_dir: A[
        str | None,
        Arg(
            help=(
                "Rollout-host-local directory (e.g. NVMe) holding a full HF checkpoint kept in "
                "sync by each engine's /pull_weights: every host seeds it from the engine's model "
                "path and patches published deltas in place, and the engines reload from it. "
                "Required for --update-weight-transfer-mode=disk-delta. The read-side counterpart "
                "of --custom-update-weight-post-write-path is the engine's "
                "--sglang-custom-pull-weights-pre-read-hook."
            )
        ),
    ] = None
    update_weight_delta_encoding: A[
        str,
        Arg(
            type_parser=None,
            choices=["xor", "overwrite"],
            help=(
                "On-disk delta encoding for disk-delta weight sync. 'xor' (default): new ^ old — "
                "smallest wire and fastest, but an involution that must be applied exactly once "
                "against the correct base (applying it twice reverts). 'overwrite': changed positions "
                "+ new absolute values — larger, but idempotent. Both are byte-level and dtype-blind; "
                "the engine reads the choice from each version's index metadata."
            ),
        ),
    ] = "xor"
    update_weight_delta_checksum: A[
        str,
        Arg(
            type_parser=None,
            choices=["xxh3-128", "blake3", "adler32"],
            help=(
                "Per-tensor integrity checksum for disk-delta apply. 'xxh3-128' (default): widest fast "
                "non-cryptographic digest. 'blake3': cryptographic, for untrusted storage. 'adler32': "
                "for interop. The engine reads the choice from each version's index metadata."
            ),
        ),
    ] = "xxh3-128"
    custom_update_weight_post_write_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "Path to a custom function called on each trainer rank after a disk-delta sync's "
                "files are written, before the engines read them — to publish the writes on a "
                "non-POSIX filesystem (no cross-host visibility without an explicit sync). "
                "Signature: ``def hook(args, version_dir: str, rollout_engines) -> None``; the hook gates itself."
            ),
        ),
    ] = None
    p2p_transfer_timeout: A[
        float,
        Arg(help="Timeout in seconds for each P2P transfer operation."),
    ] = 30.0
    update_weight_engine_request_timeout: A[
        float,
        Arg(help="Seconds allowed for one weight-update request to a rollout engine before its cell is given up."),
    ] = 300.0
    update_weights_timeout: A[
        float,
        Arg(help="Seconds the trainer controller waits for one trainer cell's update_weights before giving it up."),
    ] = 600.0
    p2p_transport: A[
        str,
        Arg(
            type_parser=None,
            choices=["mooncake", "nixl"],
            help=(
                "What a P2P weight update writes over. The rollout engines must publish their weights for it: "
                "--sglang-remote-instance-weight-loader-start-seed-via-transfer-engine for mooncake, "
                "--sglang-remote-instance-weight-loader-start-seed-via-nixl for nixl."
            ),
        ),
    ] = "mooncake"
    tpu_sync_parallelism: A[
        int,
        Arg(help="Per-rank worker parallelism for tpu-sync DCN weight transfer."),
    ] = 8
    tpu_sync_group_size: A[
        int,
        Arg(help="Tree broadcast group size for tpu-sync DCN weight transfer."),
    ] = 16
    tpu_sync_num_groups: A[
        int,
        Arg(
            help=(
                "Transfer rounds per tpu-sync weight sync, each a contiguous range of layers. An engine stages one "
                "round's weights in HBM at a time, so more rounds lower its staging peak; a model whose staging does "
                "not fit next to its weights needs several."
            )
        ),
    ] = 1
    tpu_sync_registration_timeout: A[
        float,
        Arg(
            help="Seconds to wait for trainer and rollout units to register with the tpu-sync / tpu-delta controller."
        ),
    ] = 120.0
    tpu_sync_release_staging_hbm: A[
        bool,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Unbind tpu-sync staging HBM buffers on rollout engines right after H2D so zero staging HBM stays "
                "resident during generation."
            ),
        ),
    ] = True
    tpu_sync_return_after_d2h: A[
        bool,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "With train_async.py (with or without --fully-async), return from steady-state tpu-delta weight "
                "updates right after trainer D2H and HBM release, running encode/send/install in background threads "
                "overlapped with the next training step. Sync #1 and full re-anchors always run synchronously."
            ),
        ),
    ] = False


class RolloutRelatedRolloutOnlyConfig(BaseConfig):
    require_prefill_weight_versions: bool

    # hooks named by --rollout-data-yaml-config datasets, resolved at startup and keyed by path; not a flag
    rollout_dataset_functions: dict[str, CustomFunctionConfig] = {}
    namespaced_radix_cache: A[
        bool | None,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Whether every generation request carries a radix cache key naming the rollout call "
                "the sample started under, so prefix KV computed under old weights cannot serve "
                "samples of a later call. Defaults to true when --fully-async is combined with "
                "--pause-generation-mode in_place, where the engine never flushes the cache and the "
                "staleness of a shared prompt is otherwise unbounded; an explicit "
                "--no-namespaced-radix-cache is respected."
            ),
        ),
    ] = None
    max_seq_len: A[
        int | None,
        Arg(
            help=(
                "Max tokens in one trajectory: its prompt plus every completion and environment response. "
                "On /generate, each request's max_new_tokens is lowered so prompt and completion fit it, and "
                "a request with no room left stops the sample as TRUNCATED. Under the session server, agent "
                "functions receive it in metadata and decide when to stop, and sample assembly truncates the "
                "collected samples to it. An agentic dataset in --rollout-data-yaml-config may set a lower "
                "max_seq_len. "
                "It should not exceed `max_position_embeddings` in the HuggingFace model's `config.json`; "
                "under the session server the engine context must also fit one --rollout-max-response-len "
                "response past it."
            )
        ),
    ] = None
    rollout_max_prompt_len: A[
        int | None,
        Arg(
            help=(
                "The maximum length of the prompt for the inference engine during rollout. "
                "If set, we will filter out the long prompts during initialization of the global dataset. "
                "This is not recommended if the dataset is large."
            )
        ),
    ] = None
    rollout_skip_special_tokens: A[
        bool,
        Arg(
            help=(
                "Whether to skip special tokens in the response during rollout. "
                "This is useful when you want to use the response as a prompt for the next rollout."
            )
        ),
    ] = False
    rollout_stop: A[
        list[str] | None,
        Arg(
            type_parser=str,
            nargs="+",
            help=(
                "The stop words for the inference engine during rollout. "
                "It can be a list of strings or a single string. "
                "It may be hard to pass special tokens in command line, in that case rollout_stop_token_ids can be used."
            ),
        ),
    ] = None
    rollout_stop_token_ids: A[
        list[int] | None,
        Arg(
            type_parser=int,
            nargs="+",
            help=(
                "The stop token ids for the inference engine during rollout. "
                "It can be a list of integers or a single integer."
            ),
        ),
    ] = None
    rollout_shuffle: A[
        bool,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Whether to shuffle the prompts once per epoch during rollout (seeded by --rollout-seed). "
                "Pass --no-rollout-shuffle to read the prompts in file order."
            ),
        ),
    ] = True
    rollout_seed: A[
        int,
        Arg(
            help=(
                "The seed for the random number generator during rollout. "
                "This is used to shuffle the prompts and also for the random sampling of the prompts."
            )
        ),
    ] = 42
    # sampling
    over_sampling_batch_size: A[
        int | None,
        Arg(
            help=(
                "This defines the granularity of the sampling batch in the rollout function. "
                "When the number of available samples falls below the target, a sampling "
                "operation of size over_sampling_batch_size will be triggered."
                "Regardless of whether partial rollout is used or filters are applied, "
                "the sampling granularity is always determined by this value. "
                "If this value is None, rollout_batch_size will be used as the default over_sampling_batch_size."
            )
        ),
    ] = None
    dynamic_sampling_filter_path: A[
        str | None,
        Arg(
            help=(
                "This is the filter function for dynamic sampling. "
                "It should be able to judge whether the result of a prompt should be selected or not."
                "We will do dynamic filter for sampling as in DAPO. e.g. not all correct or all wrong samples."
                "You could use `miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std` as an example."
            )
        ),
    ] = None
    rollout_submission_granularity: A[
        str | None,
        Arg(
            choices=["group", "sample"],
            help=(
                "Granularity at which a completed unit frees rollout submission capacity. "
                "`group` holds a slot until the whole prompt group returns; `sample` frees each "
                "slot as its own sample finishes, so a replacement group goes out once "
                "n_samples_per_prompt samples complete, whichever groups they came from. "
                "Prompt groups are submitted whole either way. Unset picks the driver default: "
                "`sample` under --fully-async, where groups completed beyond the batch are queued "
                "for later steps; `group` otherwise, where they are aborted at the end of the step "
                "and, without --partial-rollout, discarded."
            ),
        ),
    ] = None

    partial_rollout: A[
        bool,
        Arg(
            help=(
                "Whether to use partial rollout. "
                "If set, the unfinished samples during dynamic sampling will be recycled back to data buffer. "
                "This is useful for long responses."
            )
        ),
    ] = False
    mask_offpolicy_in_partial_rollout: A[
        bool,
        Arg(
            help=(
                "Whether to mask previous generation in partial rollout. "
                "If set, only on-policy generated tokens will be used in training"
            )
        ),
    ] = False
    max_weight_staleness: A[
        int | None,
        Arg(
            help=(
                "Maximum allowed gap between a group's oldest generated-token weight version and the current "
                "engine weight version. Prompt KV weight staleness is not considered. "
                "Groups exceeding this threshold are recycled back to "
                "the data buffer instead of being sent to training. Only effective in fully "
                "async mode. None (default) disables staleness filtering."
            )
        ),
    ] = None
    async_submit_within_staleness: A[
        bool,
        Arg(
            help=(
                "Also apply --max-weight-staleness N when the fully async producer submits a group: the default "
                "data buffer admits one only while the buffered and in-flight groups number fewer than "
                "N * rollout_batch_size, plus one rollout_batch_size while a training step waits for its batch. "
                "N = 0 makes generation synchronous. Requires one weight version per training step, and a data "
                "buffer that implements admits()."
            )
        ),
    ] = False
    async_max_concurrent_samples: A[
        int | None,
        Arg(
            help=(
                "Maximum number of concurrently generating trajectories in fully async mode, "
                "decoupling generation concurrency from the training batch size. None (default) "
                "keeps the legacy bound of one training batch worth of trajectories "
                "(rollout_batch_size groups, i.e. rollout_batch_size * n_samples_per_prompt)."
            )
        ),
    ] = None
    async_data_buffer_capacity_factor: A[
        float,
        Arg(
            help=(
                "Capacity of the finished-group data buffer between rollout production and "
                "training consumption in fully async mode, as a multiple of rollout_batch_size "
                "(floor(factor * rollout_batch_size) groups). When the buffer is full the "
                "producer blocks until training consumes, so generation cannot run "
                "unboundedly ahead of training."
            )
        ),
    ] = 2.0
    async_data_buffer_selection: A[
        str,
        Arg(
            choices=["fifo", "random"],
            help=(
                "Which buffered groups a training step takes in fully async mode: fifo (default) takes the "
                "earliest finished; random takes a uniformly random subset, seeded by --rollout-seed. Either "
                "way the groups taken, and those left, keep their completion order."
            ),
        ),
    ] = "fifo"
    custom_async_data_buffer_path: A[
        str | None,
        Arg(
            help=(
                "Path to a custom DataBuffer subclass replacing the fully async finished-group "
                "data buffer (see miles/rollout/fully_async_data_buffer.py). Constructed with "
                "DataBufferConstructorInput; it takes over dataflow/staleness control, so the "
                "--async-data-buffer-* args apply only if the custom class reads them."
            )
        ),
    ] = None
    custom_rollout_log_function_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "The custom function for logging rollout data. The signature of the functions is: "
                "def log_rollout_data(rollout_id, args, samples, rollout_extra_metrics, rollout_time) -> bool. "
                "The return value indicates whether to skip the default logging. "
            ),
        ),
    ] = None
    custom_eval_rollout_log_function_path: A[
        CustomFunctionConfig | None,
        Arg(
            help=(
                "The custom function for logging eval rollout data. "
                "def log_eval_rollout_data(rollout_id, args, data, extra_metrics) -> bool. "
                "The return value indicates whether to skip the default logging. "
            ),
        ),
    ] = None
    buffer_filter_path: A[
        str | None,
        Arg(
            help=(
                "Path to the buffer filter function. "
                "It should be able to select the samples in the buffer. "
                "The function should take list[list[Sample]] and return list[list[Sample]]."
            )
        ),
    ] = None
