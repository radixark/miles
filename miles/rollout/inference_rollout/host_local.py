"""Host-local rollout: one batch request per attached engine host (``--rollout-host-local-port``).

The rollout executor keeps the data cursor, the policy version and the training batch. For each training rollout
it takes ``--rollout-batch-size`` prompt groups from the data source, deals whole groups to the hosts that serve the
engines of ``--rollout-external-engine-addrs`` in proportion to their engine counts, and sends each host one
request. The companion on that host (``miles.rollout.inference_rollout.host_local_companion``) generates the samples
on its own engines with the run's generate path, grades them with the run's reward function, and sends back the
fields it computed on the samples wire of the session server. The executor overlays those fields on its own
samples and fails the rollout unless every sample came back generated at the requested weight version and graded;
nothing falls back to the central path.
"""

import asyncio
import dataclasses
import hashlib
import json
import logging
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from miles.ray.rollout.external_engine_provider import _canonicalize_host, _compute_external_engine_urls
from miles.rollout.base_types import (
    RolloutFnConstructorInput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
    compute_kv_cache_namespace,
    stamp_kv_cache_namespace,
)
from miles.rollout.filter_hub.base_types import MetricGatherer
from miles.rollout.filter_hub.common_filters import apply_preput_filters
from miles.rollout.inference_rollout.inference_rollout_common import InferenceRolloutFn, stamp_sample_lineage
from miles.rollout.session.auth import _read_token_file, bearer_auth_headers
from miles.rollout.session.samples.codec import COMPUTED_FIELDS_V2, decode_samples_and_merge_input_sample
from miles.utils import dumper_utils
from miles.utils.http_utils import post_buffer_no_retry, wrap_ipv6
from miles.utils.types import RewardSpec, Sample

logger = logging.getLogger(__name__)

ROLLOUT_ROUTE = "/host_local/rollout"
PROTOCOL_VERSION = 1
# The computed fields a companion sends back: the samples wire allowlist that carries the reward.
REPLY_FIELDS = COMPUTED_FIELDS_V2


class HostLocalRolloutError(RuntimeError):
    """A host-local batch that cannot be trained on; the rollout fails instead of falling back."""


@dataclasses.dataclass(frozen=True)
class EngineHost:
    """The attached engines of one host, keyed by the host as their addresses spell it."""

    host: str
    engine_urls: tuple[str, ...]

    def companion_url(self, port: int) -> str:
        return f"http://{wrap_ipv6(self.host)}:{port}"


def compute_engine_hosts(args) -> tuple[EngineHost, ...]:
    """Group the engines of --rollout-external-engine-addrs by host, in the order the flag lists them."""
    engine_urls_of_host: dict[str, list[str]] = {}
    for url in _compute_external_engine_urls(args):
        engine_urls_of_host.setdefault(urlsplit(url).hostname, []).append(url)
    return tuple(EngineHost(host=host, engine_urls=tuple(urls)) for host, urls in engine_urls_of_host.items())


def find_engine_host(hosts: tuple[EngineHost, ...], host: str) -> EngineHost:
    """The engine host a companion serves, with ``host`` spelled as in --rollout-external-engine-addrs."""
    wanted = urlsplit(f"http://{wrap_ipv6(_canonicalize_host(host.strip('[]')))}").hostname
    for engine_host in hosts:
        if engine_host.host == wanted:
            return engine_host
    raise ValueError(
        f"{host!r} serves none of the engines of --rollout-external-engine-addrs (hosts: {[h.host for h in hosts]})"
    )


def assign_groups(groups: list[list[Sample]], hosts: tuple[EngineHost, ...]) -> list[list[list[Sample]]]:
    """Deal whole prompt groups to the engines in turn; a host gets the groups dealt to its engines."""
    owners = [index for index, host in enumerate(hosts) for _ in host.engine_urls]
    assigned: list[list[list[Sample]]] = [[] for _ in hosts]
    for position, group in enumerate(groups):
        assigned[owners[position % len(owners)]].append(group)
    return assigned


def compute_contract_digest(args, *, sampling_params: dict[str, Any]) -> str:
    """Digest of the settings that decide how a sample is generated and graded.

    The companions parse the run's arguments themselves and never load code or settings from a request, so every
    request carries the executor's digest and a companion refuses a batch whose digest differs from its own.
    """
    contract = dict(
        sampling_params=sampling_params,
        hf_checkpoint=args.hf_checkpoint,
        chat_template_path=args.chat_template_path,
        n_samples_per_prompt=args.n_samples_per_prompt,
        rollout_seed=args.rollout_seed,
        enable_deterministic_inference=args.sglang.common_value("enable_deterministic_inference"),
        max_seq_len=args.max_seq_len,
        rm_type=args.rm_type,
        rm_url=args.rm_url,
        reward_key=args.reward_key,
        group_rm=args.group_rm,
        custom_rm_path=None if args.custom_rm_path is None else args.custom_rm_path.model_dump(mode="json"),
        engine_urls=_compute_external_engine_urls(args),
    )
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def read_auth_token(path: str) -> str:
    return _read_token_file(path, source="--rollout-host-local-auth-token-file")


def encode_input_sample(sample: Sample) -> dict[str, Any]:
    """The fields of a fresh sample that decide how a companion generates and grades it."""
    return dict(
        group_index=sample.group_index,
        index=sample.index,
        rollout_id=sample.rollout_id,
        prompt=sample.prompt,
        label=sample.label,
        metadata=sample.metadata,
        reward_spec=None if sample.reward_spec is None else dataclasses.asdict(sample.reward_spec),
        max_response_len=sample.max_response_len,
        routing_key=sample.routing_key,
        kv_cache_namespace=sample.kv_cache_namespace,
        request_priority=sample.request_priority,
    )


INPUT_FIELDS = frozenset(encode_input_sample(Sample()))


def decode_input_sample(fields: dict[str, Any]) -> Sample:
    if fields.keys() != INPUT_FIELDS:
        raise ValueError(f"host-local input sample fields {sorted(fields)} are not {sorted(INPUT_FIELDS)}")
    reward_spec = fields["reward_spec"]
    return Sample(**(fields | {"reward_spec": None if reward_spec is None else RewardSpec(**reward_spec)}))


def check_fresh_groups(groups: list[list[Sample]], *, n_samples_per_prompt: int) -> None:
    """Every group must be a fresh text prompt group that a companion can generate from its input fields alone."""
    for group in groups:
        if len(group) != n_samples_per_prompt or len({sample.group_index for sample in group}) != 1:
            raise HostLocalRolloutError(f"expected one group of {n_samples_per_prompt} samples, got {len(group)}")
        for sample in group:
            if (
                sample.status != Sample.Status.PENDING
                or sample.response
                or sample.tokens
                or sample.reward is not None
                or sample.weight_versions
                or sample.multimodal_inputs is not None
                or sample.generate_function_path is not None
                or sample.agent_function_path is not None
                or sample.trainer_model_id is not None
            ):
                raise HostLocalRolloutError(
                    f"sample {sample.index} is not a fresh text sample of the run's own generate path; "
                    "host-local rollout generates only those"
                )


def overlay_computed_fields(sample: Sample, computed: Sample) -> None:
    """Copy what a companion computed onto the executor's sample, which keeps its identity and training fields."""
    for field in REPLY_FIELDS:
        value = getattr(computed, field)  # config-access-exempt: copies the samples-wire fields REPLY_FIELDS names
        if field == "metadata":
            sample.metadata.update(value)
        elif field != "reward" or value is not None:
            setattr(sample, field, value)
    stamp_sample_lineage(sample, source_sample_index=sample.index)


def check_generated_at(sample: Sample, *, weight_version: int) -> None:
    """Every response token must carry the requested weight version, so a stale engine cannot slip a sample in."""
    expected = str(weight_version)
    spans = sample.all_weight_version_spans
    versions = {span.version for span in spans + sample.all_prefill_weight_version_spans}
    if versions - {expected}:
        raise HostLocalRolloutError(
            f"sample {sample.index} was generated under weight versions {sorted(versions)}, not {expected}"
        )
    if sum(span.abs_end - span.abs_start for span in spans) != sample.response_length:
        raise HostLocalRolloutError(
            f"sample {sample.index}: the engine reported no weight version for some of its "
            f"{sample.response_length} response tokens"
        )


def check_scored_group(args, group: list[Sample], *, weight_version: int, metric_gatherer: MetricGatherer) -> None:
    """A returned group trains only if every sample finished at the requested weight version and has a reward."""
    for sample in group:
        if sample.status not in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED):
            raise HostLocalRolloutError(f"sample {sample.index} came back {sample.status.value}")
        check_generated_at(sample, weight_version=weight_version)
    # The central path's aborted and missing-reward checks and raw-reward metric; a dropped group would leave a hole.
    output = apply_preput_filters(args, None, group, metric_gatherer=metric_gatherer)
    if not output.keep:
        raise HostLocalRolloutError(f"group {group[0].group_index} cannot be trained on: {output.reason}")


class HostLocalRollout:
    """The executor side of host-local rollout: one request per attached engine host and training rollout."""

    def __init__(self, args, *, sampling_params: dict[str, Any]) -> None:
        self._args = args
        self._hosts = compute_engine_hosts(args)
        self._auth_headers = bearer_auth_headers(read_auth_token(args.rollout_host_local_auth_token_file))
        self._contract = compute_contract_digest(args, sampling_params=sampling_params)

    async def generate(
        self,
        input: RolloutFnTrainInput,
        data_source: Callable[[int], list[list[Sample]]],
        *,
        kv_cache_namespace: str | None,
    ) -> RolloutFnTrainOutput:
        if input.trainer_model_id is not None or input.weight_version is None:
            raise HostLocalRolloutError(
                "host-local rollout serves one policy at a published weight version; train.py publishes one "
                "before the first rollout"
            )
        args = self._args
        await dumper_utils.configure_sglang(args)
        groups = data_source(args.rollout_batch_size)
        stamp_kv_cache_namespace(groups, namespace=kv_cache_namespace)
        check_fresh_groups(groups, n_samples_per_prompt=args.n_samples_per_prompt)
        assigned = assign_groups(groups, self._hosts)
        await _settle_all(
            [
                self._dispatch(host, host_groups, rollout_id=input.rollout_id, weight_version=input.weight_version)
                for host, host_groups in zip(self._hosts, assigned, strict=True)
                if host_groups
            ]
        )

        metric_gatherer = MetricGatherer()
        for group in groups:
            check_scored_group(args, group, weight_version=input.weight_version, metric_gatherer=metric_gatherer)
        logger.info(
            "Host-local rollout %s done at weight version %s: groups per host %s",
            input.rollout_id,
            input.weight_version,
            {host.host: len(host_groups) for host, host_groups in zip(self._hosts, assigned, strict=True)},
        )
        return RolloutFnTrainOutput(
            samples=sorted(groups, key=lambda group: group[0].index), metrics=metric_gatherer.collect()
        )

    async def _dispatch(
        self, host: EngineHost, groups: list[list[Sample]], *, rollout_id: int, weight_version: int
    ) -> None:
        samples = [sample for group in groups for sample in group]
        identity = dict(
            protocol=PROTOCOL_VERSION, host=host.host, rollout_id=rollout_id, weight_version=weight_version
        )
        request = identity | dict(
            contract=self._contract, groups=[[encode_input_sample(sample) for sample in group] for group in groups]
        )
        start = time.monotonic()
        # One attempt, never replayed elsewhere; no deadline, as the central path waits for its slowest sample too.
        payload = await post_buffer_no_retry(
            host.companion_url(self._args.rollout_host_local_port) + ROLLOUT_ROUTE,
            request,
            timeout=None,
            headers=self._auth_headers,
        )
        reply = await asyncio.to_thread(decode_samples_and_merge_input_sample, payload, Sample(), fields=REPLY_FIELDS)
        replied = reply.session_metadata
        if (answered := {key: replied.get(key) for key in identity}) != identity:
            raise HostLocalRolloutError(f"the companion on {host.host} answered {answered}, not {identity}")
        if replied.get("indices") != [sample.index for sample in samples] or len(reply.samples) != len(samples):
            raise HostLocalRolloutError(
                f"the companion on {host.host} returned other samples than it was sent: missing, duplicate or reordered"
            )
        for sample, computed in zip(samples, reply.samples, strict=True):
            overlay_computed_fields(sample, computed)
        logger.info(
            "Host-local batch: rollout %s on %s, %d groups, %d reply bytes in %.3f s",
            rollout_id,
            host.host,
            len(groups),
            len(payload),
            time.monotonic() - start,
        )


async def _settle_all(calls: list) -> None:
    """Wait for every host before failing, so no companion is still working on a rollout that has failed."""
    results = await asyncio.gather(*calls, return_exceptions=True)
    errors = [result for result in results if isinstance(result, BaseException)]
    for error in errors[1:]:
        logger.error("Another host-local batch of the failed rollout also failed: %r", error)
    if errors:
        raise errors[0]


class HostLocalRolloutFn(InferenceRolloutFn):
    """The built-in rollout function, with training rollouts generated by the companions of the engine hosts.

    ``--rollout-host-local-port`` selects it in place of ``InferenceRolloutFn``; eval keeps the inherited path.
    """

    def __init__(self, input: RolloutFnConstructorInput) -> None:
        super().__init__(input)
        if input.args.rollout_host_local_port is None:
            raise ValueError("HostLocalRolloutFn is selected by --rollout-host-local-port, which is not set")
        self._host_local = HostLocalRollout(input.args, sampling_params=self.state.sampling_params)

    async def _call_train(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        return await self._host_local.generate(
            input,
            self.data_source.get_samples,
            kv_cache_namespace=compute_kv_cache_namespace(self.state.args, input),
        )
