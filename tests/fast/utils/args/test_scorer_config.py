"""--scorer-config, read and checked at startup against the pools and models its scorers name."""

import pytest
import yaml
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

from miles.rollout.rm_hub.vlm_judge import JudgeRubric, ScoreField

RUBRIC = JudgeRubric(instructions="Rate it.", fields={"adherence": ScoreField(1, 10)})
NOT_A_RUBRIC = "Rate it."
_POOL = dict(name="hpsv3", scorer_path="unused.Scorer", num_workers=1, uses_gpu=True, batch_size=4)
_HPSV3 = dict(name="hpsv3", backend="worker", target="hpsv3", zero_on_failure=False, timeout_secs=60)
_JUDGE = dict(
    name="judge",
    backend="sglang",
    target="judge",
    clip_rubric_path=f"{__name__}.RUBRIC",
    zero_on_failure=True,
    timeout_secs=300,
)
_POLICY = "  - name: policy\n    server_groups:\n      - {worker_type: regular, num_gpus: 1}\n"


def _model(*, name: str = "judge", role: str | None = "reward", kind: str = "text") -> str:
    return (
        f"  - name: {name}\n    model_path: /models/{name}\n    update_weights: false\n"
        + (f"    role: {role}\n" if role is not None else "")
        + f"    server_groups:\n      - {{worker_type: regular, num_gpus: 1, engine_kind: {kind}}}\n"
    )


def _parse(tmp_path, scorers: list[dict], *, models: str | None = None, pools: bool = True, argv=()):
    (tmp_path / "service.yaml").write_text(yaml.safe_dump(scorers))
    (tmp_path / "pools.yaml").write_text(yaml.safe_dump([_POOL]))
    (tmp_path / "sglang.yaml").write_text("sglang:\n" + _POLICY + (_model() if models is None else models))
    pool_argv = ("--reward-pool-config", str(tmp_path / "pools.yaml")) if pools else ()
    return parse_fsdp_test_config(
        "--scorer-config",
        str(tmp_path / "service.yaml"),
        *pool_argv,
        "--sglang-config",
        str(tmp_path / "sglang.yaml"),
        "--rollout-num-gpus",
        "2",
        "--num-gpus-per-node",
        "4",
        *argv,
    )


def test_a_worker_and_an_sglang_scorer_share_one_list_of_names(tmp_path):
    hpsv3, judge = _parse(tmp_path, [_HPSV3, _JUDGE]).scorers

    assert (hpsv3.name, hpsv3.backend, hpsv3.target, hpsv3.zero_on_failure, hpsv3.max_retries) == (
        "hpsv3",
        "worker",
        "hpsv3",
        False,
        3,
    )
    assert (judge.backend, judge.target, judge.rubric_paths, judge.timeout_secs) == (
        "sglang",
        "judge",
        {"clip": f"{__name__}.RUBRIC"},
        300,
    )


def test_a_run_without_the_flag_has_no_scorers():
    assert parse_fsdp_test_config().scorers == []


@pytest.mark.parametrize(
    ("scorers", "models", "rule"),
    [
        pytest.param(
            [_HPSV3, _JUDGE | dict(name="hpsv3")], None, r"unique, but \['hpsv3'\] repeat", id="repeated-name"
        ),
        pytest.param(
            [_HPSV3 | dict(target="pick")], None, "pool 'pick', not in --reward-pool-config", id="unknown-pool"
        ),
        pytest.param([_HPSV3 | dict(name="hpsv3_pool")], None, r"names \['hpsv3_pool'\] must be", id="a-pool-s-name"),
        pytest.param([_JUDGE | dict(name="samples")], None, r"names \['samples'\] must be", id="an-argument-s-name"),
        pytest.param(
            [_JUDGE | dict(name="clip-judge")], None, r"names \['clip-judge'\] must be", id="not-an-identifier"
        ),
        pytest.param([_JUDGE | dict(name="lambda")], None, r"names \['lambda'\] must be", id="a-keyword"),
        pytest.param(
            [_HPSV3 | dict(clip_rubric_path=f"{__name__}.RUBRIC")], None, "sglang-only", id="worker-with-a-rubric"
        ),
        pytest.param([_HPSV3 | dict(max_concurrency=4)], None, "sglang-only", id="worker-with-max-concurrency"),
        pytest.param([_HPSV3 | dict(max_retries=0)], None, "a worker makes one attempt", id="worker-with-max-retries"),
        pytest.param(
            [_HPSV3 | dict(retry_initial_delay_secs=1.0)],
            None,
            "a worker makes one attempt",
            id="worker-with-retry-delay",
        ),
        pytest.param(
            [_JUDGE | dict(target="jugde")], None, "model 'jugde', not in --sglang-config", id="unknown-model"
        ),
        pytest.param(
            [_JUDGE | dict(backend="worker", target="judge")],
            None,
            "pool 'judge', not in --reward-pool-config",
            id="a-model-is-no-worker",
        ),
        pytest.param([_JUDGE], _model(role=None), "must have role: reward", id="not-a-reward-model"),
        pytest.param([_JUDGE | dict(clip_rubric_path=None)], None, "needs image_rubric_path", id="no-rubric"),
        pytest.param(
            [_JUDGE | dict(image_rubric_path=f"{__name__}.NOT_A_RUBRIC")],
            None,
            "is not a JudgeRubric",
            id="not-a-rubric",
        ),
    ],
)
def test_each_broken_rule_is_named(tmp_path, scorers, models, rule):
    with pytest.raises(ValueError, match=f"--scorer-config breaks these rules: .*{rule}"):
        _parse(tmp_path, scorers, models=models)


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(dict(_HPSV3, backend="pool"), id="unknown-backend"),
        pytest.param({key: value for key, value in _HPSV3.items() if key != "target"}, id="no-target"),
        pytest.param(_HPSV3 | dict(pool="hpsv3"), id="the-old-pool-field"),
    ],
)
def test_an_entry_without_a_known_backend_and_a_target_is_refused(tmp_path, entry):
    with pytest.raises(ValueError, match="RewardScorerConfig"):
        _parse(tmp_path, [entry])


def test_a_diffusion_model_is_no_judge(tmp_path):
    models = _model(name="generator", role=None, kind="diffusion")
    with pytest.raises(ValueError, match="judge model 'generator' must have role: reward"):
        _parse(tmp_path, [_JUDGE | dict(target="generator")], models=models, argv=("--router", "miles"))


def test_the_v1_rollout_cannot_reach_the_scorers(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_USE_LEGACY_ROLLOUT_V1", "1")
    class_based = "miles.rollout.inference_rollout.inference_rollout_common.InferenceRolloutFn"
    argv = ("--rollout-function-path", class_based, "--eval-function-path", class_based)
    with pytest.raises(ValueError, match="need the v2 rollout"):
        _parse(tmp_path, [_JUDGE], pools=False, argv=argv)


@pytest.mark.parametrize("flag", ["--rollout-function-path", "--eval-function-path"])
def test_a_plain_rollout_function_cannot_reach_the_scorers(tmp_path, flag):
    with pytest.raises(ValueError, match="class-based rollout and eval functions"):
        _parse(tmp_path, [_JUDGE], pools=False, argv=(flag, "miles.rollout.sglang_rollout.generate_rollout"))
