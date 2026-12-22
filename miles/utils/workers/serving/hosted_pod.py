"""PID 1 of a colocated trainer pod: the trainer's ranks plus the engine workers this pod hosts.

The engines share the trainer's gpus, and on Kubernetes a gpu belongs to one pod, so they run here as processes of
the trainer's container instead of in pods of their own. `hosted_slots` says which engine workers are this pod's;
each one's command is built here, where its cell, worker index, devices, ports and addresses are all known.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Mapping
from typing import Any

from miles.ray.specs.inference import InferenceEngineSpec
from miles.utils.args.configs.scaling import ScalingConfig
from miles.utils.args.runtime import AllConfig
from miles.utils.args.schema import validate_complete_config
from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.workers.env_vars import (
    CELL_INDEX_ENV_VAR,
    HOSTED_LAYOUT_ENV_VAR,
    POD_INDEX_ENV_VAR,
    POD_IP_ENV_VAR,
    SUBPROCESS_INDEX_ENV_VAR,
    WORKER_METADATA_ENV_VAR,
)
from miles.utils.workers.hosted_layout import HostedLayout, HostedPool, HostedSlot, hosted_slots
from miles.utils.workers.process_supervisor import SupervisedProcess, supervise_processes
from miles.utils.workers.serving.utils import IPV4_WILDCARD_HOST, split_worker_argv
from miles.utils.workers.serving.worker_identity import read_worker_metadata
from miles.utils.workers.worker_spec import HostAndPort, LaunchCommandContext, NamedHostAndPorts

_LEADER_ADDRESS_ENV_VAR = "LWS_LEADER_ADDRESS"


class HostedPodConfig(FrozenStrictBaseModel):
    all_args: dict[str, Any]
    pool_addrs: dict[str, list[NamedHostAndPorts]]
    env_of_pool: dict[str, dict[str, str]]
    prepare_script: str | None


def main(argv: list[str] | None = None) -> int:
    own_argv, trainer_argv = split_worker_argv(sys.argv[1:] if argv is None else argv)
    assert trainer_argv, "the trainer's command must follow '--'"
    parser = argparse.ArgumentParser(description="Run a colocated trainer pod's trainer ranks and hosted engines")
    parser.add_argument("--config", required=True, help="Serialized HostedPodConfig")
    config = validate_complete_config(
        config_class=HostedPodConfig, payload=json.loads(parser.parse_args(own_argv).config)
    )

    return supervise_processes(
        processes=[
            *_trainer_processes(trainer_argv, environ=os.environ),
            *_engine_processes(config, environ=os.environ),
        ],
        prepare_script=config.prepare_script,
    )


def _trainer_processes(trainer_argv: list[str], *, environ: Mapping[str, str]) -> list[SupervisedProcess]:
    return [
        SupervisedProcess(name=f"trainer/{rank}", argv=trainer_argv, env={SUBPROCESS_INDEX_ENV_VAR: str(rank)})
        for rank in range(read_worker_metadata(environ).workers_per_pod)
    ]


def _engine_processes(config: HostedPodConfig, *, environ: Mapping[str, str]) -> list[SupervisedProcess]:
    layout = HostedLayout.model_validate_json(environ[HOSTED_LAYOUT_ENV_VAR])
    args = AllConfig.model_validate(config.all_args)
    scaling = ScalingConfig.slice_from(args)
    spec_of_pool = {spec.name: spec for spec in InferenceEngineSpec.create(args)}
    pool_of_id = {pool.pool_id: pool for pool in layout.pools}

    return [
        _engine_process(
            spec_of_pool[slot.pool_id],
            slot=slot,
            pool=pool_of_id[slot.pool_id],
            scaling=scaling,
            config=config,
            environ=environ,
        )
        for slot in hosted_slots(layout, trainer_pod_index=int(environ.get(POD_INDEX_ENV_VAR) or 0))
    ]


def _engine_process(
    spec: InferenceEngineSpec,
    *,
    slot: HostedSlot,
    pool: HostedPool,
    scaling: ScalingConfig,
    config: HostedPodConfig,
    environ: Mapping[str, str],
) -> SupervisedProcess:
    leader_host = _host_of_trainer_pod(slot.leader_pod_index, leader_address=environ[_LEADER_ADDRESS_ENV_VAR])
    context = LaunchCommandContext(
        args=spec.args,
        scaling=scaling,
        cell_index=slot.cell_index,
        worker_in_cell_index=slot.worker_in_cell_index,
        num_workers_per_cell=pool.num_workers_per_cell,
        gpu_ids=slot.local_gpu_ids,
        local_gpu_ids=slot.local_gpu_ids,
        self_addrs={
            port.name: HostAndPort(
                host=leader_host if port.mode == "master" else IPV4_WILDCARD_HOST, port=slot.ports[port.name]
            )
            for port in pool.port_infos
        },
        reachable_host=environ[POD_IP_ENV_VAR],
        pool_addrs=config.pool_addrs,
    )
    return SupervisedProcess(
        name=f"{slot.pool_id}/{slot.cell_index}/{slot.worker_in_cell_index}",
        argv=shlex.split(spec.launch_command(context)),
        env={
            **config.env_of_pool.get(slot.pool_id, {}),
            **spec.env_var(context),
            WORKER_METADATA_ENV_VAR: pool.worker_metadata.model_dump_json(),
            CELL_INDEX_ENV_VAR: str(slot.cell_index),
            POD_INDEX_ENV_VAR: str(slot.worker_in_cell_index),
        },
    )


def _host_of_trainer_pod(pod_index: int, *, leader_address: str) -> str:
    # LeaderWorkerSet names a cell's first pod `<name>-<cell>` and its pod k > 0 `<name>-<cell>-<k>`
    leader_name, _, domain = leader_address.partition(".")
    name = leader_name if pod_index == 0 else f"{leader_name}-{pod_index}"
    return f"{name}.{domain}" if domain else name


if __name__ == "__main__":
    sys.exit(main())
