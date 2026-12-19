from __future__ import annotations

import pytest
from tests.fast.backends.sglang_utils.test_sglang_config_engine_kind import _make_args
from tests.fast.fixtures.args_fixtures import parse_fsdp_test_config, parse_megatron_test_config
from tests.fast.fixtures.sglang_config_fixtures import resolve_sglang_config

_POLICY = "  - name: policy\n    server_groups:\n      - {worker_type: regular, num_gpus: 1}\n"
_RULES = {
    "update_weights": "update_weights must be false",
    "first": "must not be the first model",
    "eval_name": "only the model named eval has role eval",
    "diffusion": "role diffusion is for diffusion models only",
    "offload": "GPUs must not be offloaded for the trainer",
}


def _judge(
    *,
    name: str = "judge",
    update_weights: str = "false",
    role: str | None = "reward",
    kind: str = "text",
    gpus: int = 1,
) -> str:
    return (
        f"  - name: {name}\n    model_path: /models/judge\n    update_weights: {update_weights}\n"
        + (f"    role: {role}\n" if role is not None else "")
        + f"    server_groups:\n      - {{worker_type: regular, num_gpus: {gpus}, num_gpus_per_engine: {gpus}, "
        + f"engine_kind: {kind}}}\n"
    )


def _resolve(tmp_path, *models: str, **overrides):
    path = tmp_path / "config.yaml"
    path.write_text("sglang:\n" + "".join(models))
    return resolve_sglang_config(_make_args(**(dict(sglang_config=str(path), rollout_num_gpus=2) | overrides)))


class TestWhichRoleAModelHas:
    def test_a_frozen_text_model_serves_the_policy_unless_it_says_otherwise(self, tmp_path):
        """A reference or reward model written before roles existed must still count toward the policy's limit."""
        assert [m.role for m in _resolve(tmp_path, _POLICY, _judge(role=None)).models] == ["policy", "policy"]
        assert [m.role for m in _resolve(tmp_path, _POLICY, _judge()).models] == ["policy", "reward"]

    @pytest.mark.parametrize("gpus", [1, 2])
    def test_a_diffusion_model_has_the_diffusion_role_without_saying_so(self, tmp_path, gpus):
        models = (_POLICY, _judge(role=None, kind="diffusion", gpus=gpus))
        cfg = _resolve(tmp_path, *models, rollout_num_gpus=1 + gpus)
        assert [m.role for m in cfg.models] == ["policy", "diffusion"]
        assert cfg.models[1].server_groups[0].num_gpus_per_engine == gpus


class TestRoleRules:
    @pytest.mark.parametrize(
        ("rule", "models", "overrides"),
        [
            ("update_weights", (_POLICY, _judge(update_weights="true")), {}),
            ("first", (_judge(), _POLICY), {}),
            ("eval_name", (_POLICY, _judge(role="eval")), {}),
            ("diffusion", (_POLICY, _judge(role="diffusion")), {}),
            ("diffusion", (_POLICY, _judge(kind="diffusion")), {}),
            (
                "offload",
                (_POLICY, _judge()),
                {
                    "colocate": True,
                    "offload_rollout": True,
                    "actor_num_gpus_per_node": 2,
                    "offload_rollout_level": ["kv_cache"],
                },
            ),
        ],
    )
    def test_each_rule_alone_is_named(self, tmp_path, rule, models, overrides):
        with pytest.raises(ValueError, match="Model '") as exc_info:
            _resolve(tmp_path, *models, **overrides)
        assert [name for name, text in _RULES.items() if text in str(exc_info.value)] == [rule]


class TestARewardModelWithTheParsersGpuLayout:
    """The real parser sets where the judge's GPUs are: under --colocate, always on the trainer's."""

    @staticmethod
    def _parse(tmp_path, *argv: str, parse=parse_fsdp_test_config):
        path = tmp_path / "config.yaml"
        path.write_text("sglang:\n" + _POLICY + _judge())
        return parse("--sglang-config", str(path), "--actor-num-gpus-per-node", "2", "--rollout-num-gpus", "2", *argv)

    @pytest.mark.parametrize(
        ("parse", "argv"),
        [
            (parse_fsdp_test_config, ("--offload-rollout",)),
            (parse_fsdp_test_config, ("--colocate", "--no-offload-rollout")),
            (parse_megatron_test_config, ("--colocate", "--no-offload-rollout", "--fully-async")),
        ],
    )
    def test_allowed_where_its_gpus_are_not_offloaded(self, tmp_path, parse, argv):
        judge = self._parse(tmp_path, *argv, parse=parse).sglang.models[1]
        assert judge.role == "reward" and not judge.server_groups[0].needs_offload

    @pytest.mark.parametrize(
        ("parse", "argv"),
        [
            (parse_fsdp_test_config, ()),
            (parse_megatron_test_config, ("--fully-async",)),
            (parse_fsdp_test_config, ("--offload-rollout-level", "kv_cache")),
            (parse_megatron_test_config, ("--fully-async", "--offload-rollout-level", "kv_cache")),
        ],
    )
    def test_refused_wherever_colocate_offloads_its_gpus(self, tmp_path, parse, argv):
        """Even a KV-only offload releases the weights at startup, and only update_weights models get them back."""
        with pytest.raises(ValueError, match="Model 'judge' with role reward .* its GPUs must not be offloaded"):
            self._parse(tmp_path, "--colocate", *argv, parse=parse)
