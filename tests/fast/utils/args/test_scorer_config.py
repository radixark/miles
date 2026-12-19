"""--scorer-config, read and checked at startup against the pools its scorers name."""

import pytest
import yaml
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config

_POOL = dict(name="hpsv3", scorer_path="unused.Scorer", num_workers=1, uses_gpu=True, batch_size=4)
_HPSV3 = dict(name="hpsv3", backend="worker", target="hpsv3", zero_on_failure=False, timeout_secs=60)


def _parse(tmp_path, scorers: list[dict]):
    (tmp_path / "service.yaml").write_text(yaml.safe_dump(scorers))
    (tmp_path / "pools.yaml").write_text(yaml.safe_dump([_POOL]))
    return parse_fsdp_test_config(
        "--scorer-config",
        str(tmp_path / "service.yaml"),
        "--reward-pool-config",
        str(tmp_path / "pools.yaml"),
        "--rollout-num-gpus",
        "2",
        "--num-gpus-per-node",
        "4",
    )


def test_a_worker_scorer_names_its_pool(tmp_path):
    (hpsv3,) = _parse(tmp_path, [_HPSV3]).scorers

    assert (hpsv3.name, hpsv3.backend, hpsv3.target, hpsv3.zero_on_failure, hpsv3.timeout_secs) == (
        "hpsv3",
        "worker",
        "hpsv3",
        False,
        60,
    )


def test_a_run_without_the_flag_has_no_scorers():
    assert parse_fsdp_test_config().scorers == []


@pytest.mark.parametrize(
    ("scorers", "rule"),
    [
        pytest.param([_HPSV3, _HPSV3 | dict(target="hpsv3")], r"unique, but \['hpsv3'\] repeat", id="repeated-name"),
        pytest.param([_HPSV3 | dict(target="pick")], "pool 'pick', not in --reward-pool-config", id="unknown-pool"),
        pytest.param([_HPSV3 | dict(name="hpsv3_pool")], r"names \['hpsv3_pool'\] must be", id="a-pool-s-name"),
        pytest.param([_HPSV3 | dict(name="samples")], r"names \['samples'\] must be", id="an-argument-s-name"),
        pytest.param([_HPSV3 | dict(name="image-score")], r"names \['image-score'\] must be", id="not-an-identifier"),
        pytest.param([_HPSV3 | dict(name="lambda")], r"names \['lambda'\] must be", id="a-keyword"),
    ],
)
def test_each_broken_rule_is_named(tmp_path, scorers, rule):
    with pytest.raises(ValueError, match=f"--scorer-config breaks these rules: .*{rule}"):
        _parse(tmp_path, scorers)


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(dict(_HPSV3, backend="pool"), id="unknown-backend"),
        pytest.param({key: value for key, value in _HPSV3.items() if key != "target"}, id="no-target"),
        pytest.param(_HPSV3 | dict(pool="hpsv3"), id="the-old-pool-field"),
        pytest.param(_HPSV3 | dict(max_retries=0), id="a-retry-a-worker-never-makes"),
    ],
)
def test_an_entry_without_a_known_backend_and_a_target_is_refused(tmp_path, entry):
    with pytest.raises(ValueError, match="RewardScorerConfig"):
        _parse(tmp_path, [entry])
