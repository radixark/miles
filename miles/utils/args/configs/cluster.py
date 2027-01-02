import argparse

from miles.utils.args.schema import A, Arg, BaseConfig
from miles.utils.workers.types import ClusterBackend, DeployComponent, KubernetesColocateMode, WorkerCommBackend


# Ray
class ClusterConfig(BaseConfig):
    starts_inference_engines: bool
    rollout_external: bool

    cluster_backend: A[
        str,
        Arg(
            choices=tuple(backend.value for backend in ClusterBackend),
            help=(
                "Which backend provides the worker processes: "
                "`ray` launches them from the driver as Ray actors, `monarch` launches them from the driver as "
                "Monarch proc meshes (one per cell), `kubernetes` expects the platform to have created them "
                "already and observes them by their pod labels."
            ),
        ),
    ] = ClusterBackend.RAY.value
    worker_comm_backend: A[
        str | None,
        Arg(
            choices=tuple(backend.value for backend in WorkerCommBackend),
            help=(
                "How the driver calls its workers: `ray` sends actor calls, `rpc` calls the http server "
                "every worker serves. Unset picks the default of the cluster backend, today `ray` under "
                "`--cluster-backend ray` and `rpc` under `--cluster-backend kubernetes` and `monarch`."
            ),
        ),
    ] = None
    deploy_component: A[
        str,
        Arg(
            choices=tuple(component.value for component in DeployComponent),
            help=(
                "Which part of the run this launch deploys: `all` deploys every worker, `trainer` the trainer "
                "controllers and their megatron ranks, `inference` a group of inference engines that registers "
                "itself into the run, and `primary` everything else (orchestration script, rollout executor, "
                "session servers, inference controller and routers). Deploying a subset takes one launch per "
                "subset, and the launch that carries the orchestration script reaches the trainer through the "
                "addresses it is given."
            ),
        ),
    ] = DeployComponent.ALL.value
    deploy_instance_id: A[
        str | None,
        Arg(
            help=(
                "Id of this deployment, telling it apart from the other deployments of the same component "
                "in the same run: a trainer id such as `trainer-a` under `--deploy-component trainer`, or an "
                "engine group id such as `inf-east` under `--deploy-component inference`. A deployment's "
                "arguments describe only what it carries, so this id selects nothing; it is required under "
                "`--deploy-component inference`, which names its engine pools by it, optional under "
                "`--deploy-component trainer`, whose config already declares the one trainer id it carries, and "
                "refused for `all` and `primary`, which a run has exactly one of."
            )
        ),
    ] = None
    init_expected_num_cells: A[
        int | dict[str, int] | None,
        Arg(
            type_parser=int,
            help=(
                "How many engine cells per model this run waits for before it starts. Defaults to the cell count "
                "the run's own engines are deployed as; declare it when the engines are deployed elsewhere and "
                "register themselves into the run, which cannot derive the number, or to keep every config "
                "unchanged while the engine deployment scales. It gates startup only, and the run keeps serving "
                "whatever registers or leaves afterwards."
            ),
        ),
    ] = None
    trainer_init_expected_num_cells: A[
        int | dict[str, int] | None,
        Arg(
            type_parser=int,
            help=(
                "How many cells per trainer this run waits for before it starts, keyed by trainer id. Defaults "
                "to the cell count the trainer's GPUs are deployed as; declare it to keep the trainer configs "
                "unchanged while the deployment scales. It gates startup only, and the trainer keeps using "
                "whatever cells appear or leave afterwards."
            ),
        ),
    ] = None
    trainer_controller_addrs: A[
        list[str] | None,
        Arg(
            type_parser=str,
            nargs="+",
            help=(
                "Address of every independently deployed trainer controller, one "
                "<trainer_id>=<host:port> entry per trainer the run drives. Required when this launch "
                "carries the orchestration script but not the trainer."
            ),
        ),
    ] = None
    inference_controller_addr: A[
        str | None,
        Arg(
            help=(
                "Address of the one inference controller of the run, as host:port. Given "
                "to a `--deploy-component inference` launch, whose reporter registers the engines it deploys "
                "into that controller."
            )
        ),
    ] = None
    rollout_num_gpus_per_engine: A[
        int, Arg(help="Number of GPUs per inference engine: SGLang's tp_size times --sglang-pp-size.")
    ] = 1
    num_gpus_per_node: A[
        int,
        Arg(
            help=(
                "Number of gpus per node for rollout."
                "Notice: If you are going to use less than 8 gpus per node under colocate mode, you should set this number."
            )
        ),
    ] = 8
    colocate: A[
        bool,
        Arg(
            help=(
                "Whether to colocate the inference engines and the actor. "
                "Turning this on will also set --offload to true."
            )
        ),
    ] = False
    kubernetes_colocate_mode: A[
        str | None,
        Arg(
            choices=tuple(mode.value for mode in KubernetesColocateMode),
            help=(
                "Where the engines of a `--colocate` run go under `--cluster-backend kubernetes`, which gives a "
                "GPU to one pod: `same-pod` runs them as processes of the trainer pods, so a trainer pod may hold "
                "any part of a node; `pairing` is the unmaintained previous path, which gives them zero-GPU pods "
                "on the trainer's nodes and needs a trainer that holds whole nodes. Defaults to `same-pod`; "
                "refused where it has no effect."
            ),
        ),
    ] = None
    offload: A[bool, Arg(help="Equivalent to --offload-train + --offload-rollout. ")] = False
    offload_train: A[
        bool | None,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Whether to offload the training actor to CPU while the rollout engines generate. "
                "Defaults to true when --colocate is set; an explicit --no-offload-train is respected."
            ),
        ),
    ] = None
    clear_quantized_weight_workspaces_on_offload: A[
        bool,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Drop TransformerEngine's cached quantized weights before offloading the "
                "training actor. They are rebuilt on the next forward, so backing them up "
                "to pinned host memory is pure overhead. Ignored when TransformerEngine "
                "is not in use or CUDA graphs are enabled."
            ),
        ),
    ] = True
    offload_rollout: A[
        bool | None,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Whether to offload the rollout generator to CPU during training. "
                "Defaults to true when --colocate is set; an explicit --no-offload-rollout is respected."
            ),
        ),
    ] = None
    offload_rollout_level: A[
        list[str],
        Arg(
            type_parser=str,
            nargs="+",
            help=(
                "Specifies what to offload during rollout when offload-rollout is set. "
                "Possible values: 'kv_cache', 'weight'. Default: both 'kv_cache' and 'weight'. "
                "Example: --offload-rollout-level kv_cache weight"
            ),
        ),
    ] = ["kv_cache", "weight"]
    offload_train_target: A[
        str,
        Arg(
            choices=["cpu", "disk"],
            help=(
                "Where the training actor is backed up while offloaded during rollout "
                "(only used with --offload-train on the megatron backend). "
                "'cpu' (default) keeps a pinned host copy; 'disk' streams it to node-local "
                "NVMe (--offload-train-disk-dir) for the case where even CPU RAM cannot hold it."
            ),
        ),
    ] = "cpu"
    stream_optimizer_state_to_disk: A[
        bool,
        Arg(
            help=(
                "Hold optimizer state in files on node-local NVMe, for when it does not fit the "
                "GPU *while the step runs*; --offload-train-target=disk cannot help there.\n"
                "adam: streams fp32 main params and moments through per-bucket files, one bucket "
                "resident at a time. Requires the distributed optimizer, excludes "
                "--offload-optimizer-states and --optimizer-cpu-offload.\n"
                "dist_muon: the disk backend for --chunked-optimizer-state-offload, so pass that "
                "plus a non-zero --optimizer-state-offload-fraction. --optimizer-cpu-offload is "
                "Adam-only. This bounds host residency, not the GPU restore window -- for that "
                "set --optimizer-state-offload-chunk-size-mb, which Megatron warns about at 0.\n"
                "torchtitan: with --optimizer-cpu-offload, the host-resident Adam moments live in "
                "unlinked files instead of anonymous RAM; the step still runs on the CPU."
            )
        ),
    ] = False
    stream_optimizer_state_moment_dtype: A[
        str,
        Arg(
            choices=["fp32", "bf16", "fp16", "fp8e4m3", "fp8e5m2"],
            help=(
                "On-disk dtype for the streamed Adam moments; the fp32 master copy is always "
                "fp32. This is a serialization format, not a compute precision: the step still "
                "hands fp32 tensors to FusedAdam, and the cast happens on the way to and from "
                "disk. That makes it distinct from --exp-avg-dtype / --exp-avg-sq-dtype, which "
                "change what the optimizer holds and require --use-precision-aware-optimizer, "
                "so they cannot be combined with streaming at all. "
                "The step is I/O bound and the moments tolerate less precision than the master "
                "copy, so bf16 cuts streaming volume by a third (12 bytes per param to 8). "
                "fp32 is bit-identical to keeping the moments on GPU. The fp8 options need "
                "per-block scaling for exp_avg_sq to be sound, which this does not implement, "
                "and are not recommended."
            ),
        ),
    ] = "fp32"
    stream_optimizer_state_page_cache_mb: A[
        int | None,
        Arg(
            help=(
                "Per-rank cap (MiB) on the streamed Adam state that may sit in the host page cache "
                "waiting to be written back. With a cap, a writer thread writes back and drops each "
                "flushed bucket off the step's critical path, a flush waits only while more than the "
                "cap is still waiting, and the step finishes its writeback before returning, so none "
                "of the store's files stay cached past a step and the next step reads them from disk. "
                "Unset leaves the cache to the kernel, which is fastest when host RAM holds the whole "
                "state, but a colocated run then races that cache at every pinned allocation. "
                "Initialization never leaves its writes cached either way."
            ),
        ),
    ] = None
    offload_train_disk_dir: A[
        str | None,
        Arg(
            help=(
                "Node-local directory for the disk-offload files, used by both "
                "--offload-train-target=disk and --stream-optimizer-state-to-disk (each under "
                "its own subdirectory). Should be fast local NVMe (e.g. /scratch); a tmpfs "
                "mount, which /tmp is on many systems, keeps the data in RAM and defeats both. "
                "Files are per-process and overwritten in place every step (bounded size); "
                "defaults to $SCRATCH/miles_train_offload_<uid>. Muon's optimizer-state buffers "
                "are unlinked once mapped, so their footprint shows in df but not du."
            )
        ),
    ] = None
    offload_train_disk_chunk_mb: A[
        int,
        Arg(
            help=(
                "Chunk size (MiB) for the GPU<->disk transfers, i.e. the pinned host staging "
                "buffer, which bounds host memory regardless of how much is moved. Used by both "
                "--offload-train-target=disk and --stream-optimizer-state-to-disk, and each "
                "allocates its own, so enabling both costs 2x this per rank."
            )
        ),
    ] = 256
    offload_train_retain_host_backup: A[
        bool,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Megatron with --offload-train to cpu: keep torch_memory_saver's pinned host backup allocated across "
                "offloads. By default every offload allocates and page-locks a fresh host buffer for the whole "
                "trainer state and every onload frees it, which caps the copies at a few GiB/s; a retained buffer "
                "moves at the link rate. Holds the trainer state's size in pinned host memory for the whole run."
            ),
        ),
    ] = False
    train_gc_freeze: A[
        bool,
        Arg(
            action=argparse.BooleanOptionalAction,
            help=(
                "Megatron: gc.freeze() once the actor is built, so every later full collection (each offload runs "
                "one) skips the model, optimizer and kernel caches built at init."
            ),
        ),
    ] = False
    colocate_memory_peak_device: A[
        str,
        Arg(
            choices=["cpu", "gpu"],
            help=(
                "Which device absorbs the trainer<->rollout handoff overlap. 'cpu' "
                "(default): each side offloads before the other onloads, so the "
                "engine's weight mirror and the trainer's backup briefly coexist in "
                "host memory. 'gpu': onload the other side first, so both sides "
                "briefly coexist in GPU memory instead and the two host copies never "
                "overlap. Use 'gpu' when host RAM is the tighter budget than the "
                "handoff headroom on the GPU."
            ),
        ),
    ] = "cpu"
