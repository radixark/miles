"""Check that one attention-DP engine honors the ranks chosen by sgl-router."""

import asyncio
import logging
import time
from itertools import pairwise

import httpx
from tests.ci.ci_register import register_cuda_ci
from tests.utils.dirs import get_test_data_dir, get_test_model_dir

from miles.rollout.base_types import RolloutFnInput, RolloutFnOutput
from miles.rollout.generate_utils.generate_endpoint_utils import compute_request_payload
from miles.rollout.inference_rollout.inference_rollout_common import InferenceRolloutFn
from miles.router.backend import RouterKind
from miles.utils.external_utils import command_utils
from miles.utils.http_utils import router_worker_base_urls

register_cuda_ci(
    est_time=400,
    suite="stage-c-2-gpu-h200",
    num_gpus=2,
    labels=["sglang"],
    hardware=["hopper", "blackwell"],
)

logger = logging.getLogger(__name__)


async def _workers(client: httpx.AsyncClient, router: str):
    workers = (await client.get(f"{router}/workers")).raise_for_status().json()["workers"]
    urls = [w["url"] for w in workers]
    engines = router_worker_base_urls(urls)
    if not workers:
        return None, []
    assert len(engines) == 1 and len(set(urls)) == len(urls), urls
    engine = engines[0]
    assert set(urls) <= {f"{engine}@0", f"{engine}@1"}, urls
    assert all(w["worker_type"] == "regular" for w in workers), workers
    return engine, sorted((w["url"], w["id"], w["is_healthy"]) for w in workers)


async def _wait_for_workers(client: httpx.AsyncClient, router: str):
    deadline = time.monotonic() + 120
    while True:
        engine, workers = await _workers(client, router)
        if len(workers) == 2 and all(healthy is True for _, _, healthy in workers):
            return engine, workers
        assert time.monotonic() < deadline, f"Expected two healthy attention-DP workers, got {workers}"
        await asyncio.sleep(1)


async def _generate(client: httpx.AsyncClient, url: str, payload: dict, rid: str) -> int:
    response = await client.post(f"{url}/generate", json={**payload, "rid": rid, "stream": False})
    assert response.status_code == 200, (rid, url, response.status_code, response.text[:500])
    result = response.json()
    meta = result["meta_info"]
    assert meta["id"] == rid and meta["finish_reason"]["type"] in ("stop", "length"), (rid, meta)
    assert meta["completion_tokens"] == len(result["output_ids"]) == 1, (rid, result)
    rank = meta.get("dp_rank")
    assert type(rank) is int and rank in (0, 1), (rid, meta)
    logger.info("DP routing probe %s via %s ran on rank %d", rid, url, rank)
    return rank


async def _check_routing(client: httpx.AsyncClient, router: str, payload: dict):
    engine, before = await _wait_for_workers(client, router)
    info = (await client.get(f"{engine}/server_info")).raise_for_status().json()
    topology = (info["tp_size"], info["dp_size"], info["attn_dp_size"], info["load_balance_method"])
    logger.info("DP routing workers %s, engine topology %s", before, topology)
    assert topology == (2, 1, 2, "round_robin"), topology

    # A router-selected rank bypasses SGLang's round-robin counter. If the rank is
    # ignored, the routed request consumes a turn and its two direct neighbors match.
    direct = [await _generate(client, engine, payload, "D0")]
    routed = []
    for i in range(4):
        routed.append(await _generate(client, router, payload, f"R{i}"))
        direct.append(await _generate(client, engine, payload, f"D{i + 1}"))

    _, after = await _workers(client, router)
    assert before == after, (before, after)
    assert all(a != b for a, b in pairwise(direct)), f"Engine counter advanced unexpectedly: {direct=} {routed=}"
    assert all(a != b for a, b in pairwise(routed)), f"Router did not alternate ranks: {direct=} {routed=}"


class DPAwareRollout(InferenceRolloutFn):
    async def __call__(self, input: RolloutFnInput) -> RolloutFnOutput:
        args = self.state.args
        assert args.router == RouterKind.SGLANG and args.sglang_router_policy == "round_robin"
        assert args.router_args["dp_aware"] is True, "Attention DP must automatically enable DP-aware routing"
        router = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
        payload, status = compute_request_payload(
            args,
            input_ids=self.state.tokenizer.encode("What is 1 + 1?"),
            sampling_params={"temperature": 0, "max_new_tokens": 1, "n": 1},
        )
        assert payload is not None and status is None, status
        assert "routed_dp_rank" not in payload and "data_parallel_rank" not in payload
        async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
            await _check_routing(client, router, payload)
        return await super().__call__(input)


if __name__ == "__main__":
    backend = command_utils.default_config().create_backend()
    num_gpus = 2
    model = f"{get_test_model_dir()}/Qwen3-0.6B"
    data = get_test_data_dir()
    backend.exec_command_cpu(f"hf download Qwen/Qwen3-0.6B --local-dir {model}")
    backend.hf_download_dataset("zhuzilin/gsm8k", data_dir=data)
    backend.execute_train(
        num_gpus_per_node=num_gpus,
        megatron_model_type="qwen3-0.6B",
        train_args=(
            f"--hf-checkpoint {model} "
            f"--debug-rollout-only --num-gpus-per-node {num_gpus} --actor-num-gpus-per-node {num_gpus} "
            f"--rollout-num-gpus {num_gpus} --rollout-num-gpus-per-engine {num_gpus} "
            "--sglang-pp-size 1 --sglang-attn-dp-size 2 --sglang-load-balance-method round_robin "
            "--router sglang --sglang-router-policy round_robin --router-disable-retries "
            "--rollout-function-path tests.e2e.sglang.test_dp_aware_routing.DPAwareRollout "
            f"--prompt-data {data}/gsm8k/train.parquet --input-key messages --label-key label "
            "--apply-chat-template --rm-type math --num-rollout 1 "
            "--rollout-batch-size 2 --n-samples-per-prompt 2 --global-batch-size 4 "
            "--rollout-max-response-len 16 --ci-test --no-enable-sample-ownership-checker"
        ),
    )
