import asyncio
import logging
import math
import time
import urllib.parse
from argparse import Namespace
from collections.abc import Iterable
from typing import Any

import aiohttp
import torch

from miles.utils.types import Sample

logger = logging.getLogger(__name__)

TopLogprobs = list[list[Any]]
LogprobMaps = list[dict[int, float]]

TOP_K_STRATEGIES = {"only-student", "only-teacher", "intersection", "union", "xor"}
REWARD_WEIGHT_MODES = {"student_p", "teacher_p", "none"}

STUDENT_TOP_STRATEGIES = TOP_K_STRATEGIES - {"only-teacher"}
TEACHER_TOP_STRATEGIES = TOP_K_STRATEGIES - {"only-student"}
TEACHER_ON_STUDENT_STRATEGIES = {"only-student", "union", "xor"}
STUDENT_ON_TEACHER_STRATEGIES = {"only-teacher", "union", "xor"}

# Reserved teacher name in --opd-teacher-urls used as the fallback route.
DEFAULT_TEACHER_NAME = "default"

# a teacher in a TPU shared slice loads only once every job of the slice has joined, which may take this long
_TEACHER_READY_TIMEOUT_SECS = 1800
_TEACHER_READY_POLL_SECS = 5


def _parse_name_map(values: Iterable[str] | None, flag: str, value_label: str) -> dict[str, str]:
    """Parse ``NAME=VALUE`` entries from a teacher routing flag into a map.

    Splits on the first ``=`` only, so values containing ``=`` (e.g. URL query
    strings) survive intact. Raises on malformed entries and duplicate names
    so misconfiguration fails at startup, not mid-rollout.
    """
    name_map: dict[str, str] = {}
    for entry in values or []:
        name, sep, value = entry.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not name or not value:
            raise ValueError(f"Invalid {flag} entry {entry!r}; expected NAME={value_label}.")
        if name in name_map:
            raise ValueError(f"Duplicate teacher name {name!r} in {flag}.")
        name_map[name] = value
    return name_map


def parse_teacher_urls(values: Iterable[str] | None) -> dict[str, str]:
    """Parse ``NAME=URL`` entries from ``--opd-teacher-urls`` into a routing map."""
    return _parse_name_map(values, "--opd-teacher-urls", "URL")


def parse_teacher_adapters(values: Iterable[str] | None) -> dict[str, str]:
    """Parse ``NAME=ADAPTER`` entries from ``--opd-teacher-adapters`` into a routing map.

    An adapter name is a ``lora_name`` the teacher server was launched with
    (``--lora-paths NAME=PATH``). Routing by adapter lets several specialist
    teachers share one server and one frozen base, each selected per request by
    ``lora_path`` rather than by endpoint.
    """
    return _parse_name_map(values, "--opd-teacher-adapters", "ADAPTER")


def _resolve_teacher_name(args: Namespace, sample: Sample, known: set[str]) -> str:
    """Resolve which configured teacher scores this sample.

    The sample is routed by the teacher name in
    ``sample.metadata[--opd-teacher-key]``; samples whose name is missing or
    unknown fall back to the reserved ``default`` entry, and raise if no default
    is configured — silently distilling from the wrong teacher is worse than
    failing the rollout.
    """
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    key = args.opd_teacher_key
    name = metadata.get(key)
    if name is not None and str(name) in known:
        return str(name)
    if DEFAULT_TEACHER_NAME in known:
        return DEFAULT_TEACHER_NAME
    if name is not None:
        raise ValueError(
            f"Sample metadata[{key!r}]={name!r} matches no teacher name configured by "
            f"--opd-teacher-urls/--opd-teacher-adapters (known: {sorted(known)}) "
            "and no 'default' entry is configured."
        )
    raise ValueError(f"Sample metadata is missing teacher key {key!r} and no 'default' teacher entry is configured.")


def _teacher_target_for_sample(args: Namespace, sample: Sample) -> tuple[str, str | None]:
    """Resolve ``(scoring endpoint, teacher LoRA adapter)`` for one sample.

    A teacher is its own server (``--opd-teacher-urls``), an adapter over a
    shared frozen base (``--opd-teacher-adapters``), or both; with neither map
    set every sample goes to ``--rm-url`` on the base weights.
    """
    url_map = parse_teacher_urls(args.opd_teacher_urls)
    adapter_map = parse_teacher_adapters(args.opd_teacher_adapters)
    if not url_map and not adapter_map:
        return args.rm_url, None

    name = _resolve_teacher_name(args, sample, set(url_map) | set(adapter_map))
    return url_map.get(name, args.rm_url), adapter_map.get(name)


def _get_opd_top_k(args: Namespace) -> int:
    return max(0, int(args.opd_log_prob_top_k or 0))


def _get_top_k_strategy(args: Namespace) -> str:
    strategy = args.opd_top_k_strategy
    if strategy not in TOP_K_STRATEGIES:
        raise ValueError(f"Unknown OPD top-k strategy: {strategy}")
    return strategy


def _get_reward_weight_mode(args: Namespace) -> str:
    mode = args.opd_reward_weight_mode
    if mode not in REWARD_WEIGHT_MODES:
        raise ValueError(f"Unknown OPD reward weight mode: {mode}")
    return mode


def _score_payload(
    input_ids: list[int],
    top_k: int = 0,
    token_ids: list[int] | None = None,
    token_ids_positions: list[list[int]] | None = None,
    lora_path: str | None = None,
    extra_key: str | None = None,
    priority: int | None = None,
) -> dict[str, Any]:
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "logprob_start_len": 0,
    }
    if top_k > 0:
        payload["top_logprobs_num"] = top_k
    if token_ids_positions is not None:
        # Per-position scoring (patched sglang): one id-list per input position, so the
        # teacher returns each position's own ids (sparse) instead of the global union
        # broadcast to every position (dense O(R^2)). Aligned to logprob_start_len=0.
        payload["token_ids_logprob_positions"] = token_ids_positions
    elif token_ids:
        payload["token_ids_logprob"] = token_ids
    if lora_path is not None:
        # omitting the key scores the server's base, which is what an unrouted teacher wants
        payload["lora_path"] = lora_path
    if extra_key is not None:
        payload["extra_key"] = extra_key
    if priority is not None:
        payload["priority"] = priority
    return payload


def _per_position_ids(top_logprobs: TopLogprobs, prompt_len: int) -> list[list[int]]:
    """Build one token-id list per scored input position for ``token_ids_logprob_positions``.

    ``top_logprobs`` is per response position (length == response_length). Prompt
    positions are padded with empty id-lists so the layout aligns with
    ``logprob_start_len=0`` and the existing ``_trim_input_field`` extraction
    (``values[1:][-response_length:]``) — i.e. response position r lands at index
    ``prompt_len + r``.
    """
    per_pos: list[list[int]] = [[] for _ in range(prompt_len)]
    for entries in top_logprobs:
        per_pos.append([_top_entry_token_id(e) for e in (entries or []) if e is not None])
    return per_pos


def _student_score_url(args: Namespace) -> str:
    return f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"


async def _post_json(url: str, payload: dict[str, Any], timeout_secs: int | float | None = None) -> dict[str, Any]:
    timeout = aiohttp.ClientTimeout(total=timeout_secs)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(url, json=payload) as resp:
            resp.raise_for_status()
            return await resp.json()


def _health_url(url: str) -> str:
    """The /health endpoint next to a scoring URL, keeping any path prefix and query (e.g. a gateway token)."""
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(parts._replace(path=parts.path.rstrip("/").rpartition("/")[0] + "/health"))


async def wait_teachers_ready(args: Namespace) -> None:
    """Block until every OPD teacher's server answers, so no scoring call reaches a teacher that is still loading.

    Any answer below 500 counts: a teacher behind a custom reward server may serve no /health route.
    """
    # a run that reaches its teacher through its own reward function may name no URL here
    teacher_urls = set(parse_teacher_urls(args.opd_teacher_urls).values()) or {args.rm_url} - {None, ""}
    if not teacher_urls:
        return
    deadline = time.monotonic() + _TEACHER_READY_TIMEOUT_SECS
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=_TEACHER_READY_POLL_SECS)) as session:
        for health_url in sorted(_health_url(url) for url in teacher_urls):
            logger.info(f"Waiting up to {_TEACHER_READY_TIMEOUT_SECS} s for the OPD teacher at {health_url}")
            last_error = "no response"
            while True:
                try:
                    async with session.get(health_url) as resp:
                        if resp.status < 500:
                            break
                        last_error = f"HTTP {resp.status}"
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"OPD teacher {health_url} not healthy after {_TEACHER_READY_TIMEOUT_SECS} s ({last_error})"
                    )
                await asyncio.sleep(_TEACHER_READY_POLL_SECS)


def _top_entry_token_id(entry: list[Any]) -> int:
    return int(entry[1])


def _top_entry_logprob(entry: list[Any]) -> float:
    return float(entry[0])


def _top_entries_to_map(entries: Iterable[list[Any]] | None) -> dict[int, float]:
    if not entries:
        return {}
    return {_top_entry_token_id(entry): _top_entry_logprob(entry) for entry in entries if entry is not None}


def _trim_input_field(meta_info: dict[str, Any], field: str, response_length: int) -> list[Any]:
    values = meta_info.get(field)
    if values is None:
        raise ValueError(f"Teacher response is missing meta_info.{field}.")
    # SGLang's first input logprob/top-logprob position is a placeholder.
    return values[1:][-response_length:] if response_length > 0 else []


def _input_logprob_maps(response: dict[str, Any], field: str, response_length: int) -> LogprobMaps:
    return [
        _top_entries_to_map(entries) for entries in _trim_input_field(response["meta_info"], field, response_length)
    ]


def _teacher_sampled_log_probs(response: dict[str, Any], response_length: int) -> torch.Tensor:
    input_token_logprobs = _trim_input_field(response["meta_info"], "input_token_logprobs", response_length)
    return torch.tensor([item[0] for item in input_token_logprobs], dtype=torch.float32)


def _student_top_logprobs(sample: Sample, response_length: int) -> TopLogprobs:
    top_logprobs = sample.metadata.get("opd_student_top_logprobs")
    if top_logprobs is None:
        raise ValueError(
            "Top-k OPD requires student output_top_logprobs. "
            "Ensure --opd-log-prob-top-k is set before rollout generation starts."
        )
    top_logprobs = top_logprobs[-response_length:] if response_length > 0 else []
    if len(top_logprobs) != response_length:
        raise ValueError(
            f"Student top-k logprob length mismatch: got {len(top_logprobs)}, expected {response_length}."
        )
    return top_logprobs


def _unique_ids(top_logprobs: Iterable[Iterable[list[Any]]]) -> list[int]:
    ids = set()
    for entries in top_logprobs:
        for entry in entries or []:
            if entry is not None:
                ids.add(_top_entry_token_id(entry))
    return sorted(ids)


def _ordered_unique(ids: Iterable[int]) -> list[int]:
    seen = set()
    ordered = []
    for token_id in ids:
        if token_id in seen:
            continue
        seen.add(token_id)
        ordered.append(token_id)
    return ordered


def _selected_token_ids(strategy: str, student_ids: list[int], teacher_ids: list[int]) -> list[int]:
    student_set = set(student_ids)
    teacher_set = set(teacher_ids)
    if strategy == "only-student":
        return student_ids
    if strategy == "only-teacher":
        return teacher_ids
    if strategy == "intersection":
        return [token_id for token_id in student_ids if token_id in teacher_set]
    if strategy == "union":
        return _ordered_unique([*student_ids, *teacher_ids])
    if strategy == "xor":
        return [
            token_id
            for token_id in [*student_ids, *teacher_ids]
            if (token_id in student_set) != (token_id in teacher_set)
        ]
    raise ValueError(f"Unknown OPD top-k strategy: {strategy}")


def _lookup_logprob(
    token_id: int,
    primary: dict[int, float],
    fallback: dict[int, float] | None,
    *,
    source: str,
) -> float:
    if token_id in primary:
        return primary[token_id]
    if fallback is not None and token_id in fallback:
        return fallback[token_id]
    raise ValueError(f"Missing {source} logprob for token id {token_id}.")


def _reward_weights(
    student_logps: list[float],
    teacher_logps: list[float],
    mode: str,
    *,
    normalize: bool,
) -> list[float]:
    if not student_logps:
        return []
    if mode == "student_p":
        logps = student_logps
    elif mode == "teacher_p":
        logps = teacher_logps
    elif mode == "none":
        logps = [0.0] * len(student_logps)
    else:
        raise ValueError(f"Unknown OPD reward weight mode: {mode}")

    if not normalize:
        return [math.exp(logp) for logp in logps]

    max_logp = max(logps)
    exp_vals = [math.exp(logp - max_logp) for logp in logps]
    denom = sum(exp_vals)
    if denom == 0.0:
        return [0.0] * len(logps)
    return [v / denom for v in exp_vals]


def _compute_topk_reverse_kl(
    args: Namespace,
    sample: Sample,
    reward_payload: dict[str, Any],
) -> torch.Tensor:
    response_length = sample.response_length
    if response_length == 0:
        return torch.zeros((0,), dtype=torch.float32)

    strategy = _get_top_k_strategy(args)
    weight_mode = _get_reward_weight_mode(args)

    student_top_maps = (
        [_top_entries_to_map(entries) for entries in _student_top_logprobs(sample, response_length)]
        if strategy in STUDENT_TOP_STRATEGIES
        else [{} for _ in range(response_length)]
    )

    teacher_response = reward_payload["teacher"]
    teacher_top_maps = (
        _input_logprob_maps(teacher_response, "input_top_logprobs", response_length)
        if strategy in TEACHER_TOP_STRATEGIES
        else [{} for _ in range(response_length)]
    )
    teacher_on_student_maps = (
        _input_logprob_maps(teacher_response, "input_token_ids_logprobs", response_length)
        if strategy in TEACHER_ON_STUDENT_STRATEGIES
        else [{} for _ in range(response_length)]
    )
    student_on_teacher_maps = (
        _input_logprob_maps(reward_payload["student_on_teacher"], "input_token_ids_logprobs", response_length)
        if strategy in STUDENT_ON_TEACHER_STRATEGIES
        else [{} for _ in range(response_length)]
    )

    reverse_kls = []
    normalize_weights = strategy != "xor"
    for i in range(response_length):
        student_ids = list(student_top_maps[i].keys())
        teacher_ids = list(teacher_top_maps[i].keys())
        selected_ids = _selected_token_ids(strategy, student_ids, teacher_ids)

        student_logps = []
        teacher_logps = []
        for token_id in selected_ids:
            student_logps.append(
                _lookup_logprob(
                    token_id,
                    student_top_maps[i],
                    student_on_teacher_maps[i],
                    source="student",
                )
            )
            teacher_logps.append(
                _lookup_logprob(
                    token_id,
                    teacher_top_maps[i],
                    teacher_on_student_maps[i],
                    source="teacher",
                )
            )

        weights = _reward_weights(student_logps, teacher_logps, weight_mode, normalize=normalize_weights)
        reverse_kl = sum(
            w * (s_logp - t_logp) for w, s_logp, t_logp in zip(weights, student_logps, teacher_logps, strict=True)
        )
        reverse_kls.append(reverse_kl)

    return torch.tensor(reverse_kls, dtype=torch.float32)


async def reward_func(args: Namespace, sample: Sample, **kwargs: Any) -> dict[str, Any]:
    top_k = _get_opd_top_k(args)
    # Optional per-request timeout so a hung teacher/student scoring call cannot stall
    # the whole rollout (no-op when unset).
    request_timeout = args.sglang_router_request_timeout_secs
    teacher_url, teacher_adapter = _teacher_target_for_sample(args, sample)
    if top_k == 0:
        return await _post_json(
            teacher_url, _score_payload(sample.tokens, lora_path=teacher_adapter), timeout_secs=request_timeout
        )

    strategy = _get_top_k_strategy(args)
    # Per-position scoring requires a patched teacher/student server that understands
    # token_ids_logprob_positions; default off so an unpatched server keeps working.
    per_position = args.opd_topk_per_position
    prompt_len = len(sample.tokens) - sample.response_length

    teacher_top_k = top_k if strategy in TEACHER_TOP_STRATEGIES else 0
    if strategy in TEACHER_ON_STUDENT_STRATEGIES:
        student_top = _student_top_logprobs(sample, sample.response_length)
        teacher_token_ids = _unique_ids(student_top)
    else:
        student_top = None
        teacher_token_ids = None

    if student_top is not None and per_position:
        teacher_payload = _score_payload(
            sample.tokens,
            top_k=teacher_top_k,
            token_ids_positions=_per_position_ids(student_top, prompt_len),
            lora_path=teacher_adapter,
        )
    elif teacher_token_ids is not None:
        teacher_payload = _score_payload(
            sample.tokens, top_k=teacher_top_k, token_ids=teacher_token_ids, lora_path=teacher_adapter
        )
    else:
        teacher_payload = _score_payload(sample.tokens, top_k=teacher_top_k, lora_path=teacher_adapter)
    teacher_response = await _post_json(teacher_url, teacher_payload, timeout_secs=request_timeout)

    reward_payload = {"teacher": teacher_response}
    if strategy in STUDENT_ON_TEACHER_STRATEGIES:
        teacher_top = _trim_input_field(teacher_response["meta_info"], "input_top_logprobs", sample.response_length)
        student_extra_key = sample.kv_cache_namespace
        if per_position:
            student_payload = _score_payload(
                sample.tokens,
                token_ids_positions=_per_position_ids(teacher_top, prompt_len),
                extra_key=student_extra_key,
                priority=sample.request_priority,
            )
        else:
            student_payload = _score_payload(
                sample.tokens,
                token_ids=_unique_ids(teacher_top),
                extra_key=student_extra_key,
                priority=sample.request_priority,
            )
        reward_payload["student_on_teacher"] = await _post_json(
            _student_score_url(args), student_payload, timeout_secs=request_timeout
        )

    return reward_payload


def post_process_rewards(args: Namespace, samples: list[Sample], **kwargs: Any) -> tuple[list[float], list[float]]:
    """Extract OPD signals from teacher responses.

    ``--opd-log-prob-top-k=0`` preserves the original sampled-token OPD path:
    store teacher log-probs and let training compute ``student_logp - teacher_logp``.

    ``--opd-log-prob-top-k>0`` follows the practical recipe from
    "Rethinking On-Policy Distillation" by forming a top-k token set per
    response position and storing a precomputed weighted reverse-KL estimate.
    """
    raw_rewards = [sample.get_reward_value(args) for sample in samples]
    response_lengths = [sample.response_length for sample in samples]

    if _get_opd_top_k(args) > 0:
        for sample, reward in zip(samples, raw_rewards, strict=True):
            sample.opd_reverse_kl = _compute_topk_reverse_kl(args, sample, reward)
        scalar_rewards = [0.0] * len(samples)
        return scalar_rewards, scalar_rewards

    teacher_log_probs = [
        _teacher_sampled_log_probs(reward, response_length)
        for reward, response_length in zip(raw_rewards, response_lengths, strict=True)
    ]

    for sample, t_log_probs in zip(samples, teacher_log_probs, strict=True):
        sample.teacher_log_probs = t_log_probs

    # Return scalar rewards for GRPO/PPO advantage estimator.
    # For pure on-policy distillation, we use 0.0 as the task reward.
    # The learning signal comes entirely from the OPD KL penalty.
    # If you have task rewards, you can add them here.
    scalar_rewards = [0.0] * len(samples)

    return scalar_rewards, scalar_rewards
