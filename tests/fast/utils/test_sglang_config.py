"""Unit tests for SglangConfig multi-model parsing with update_weights."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["sglang"])

import pytest
import yaml


def _write_yaml(data: dict, tmp_path) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(data))
    return str(path)


def _resolve(path: str, *, rollout_num_gpus: int, hf_checkpoint: str = "/path/to/model"):
    from argparse import Namespace

    from tests.fast.fixtures.sglang_config_fixtures import resolve_sglang_config_and_scaling

    args = Namespace(
        sglang_config=path,
        prefill_num_servers=None,
        rollout_num_gpus=rollout_num_gpus,
        rollout_num_gpus_per_engine=1,
        sglang_pp_size=1,
        sglang_pp_layer_partition=None,
        num_gpus_per_node=8,
        eval_num_gpus=0,
        starts_inference_engines=True,
        hf_checkpoint=hf_checkpoint,
        offload_rollout=False,
        debug_train_only=False,
        debug_rollout_only=False,
        colocate=False,
        actor_num_nodes=1,
        actor_num_gpus_per_node=8,
        critic_num_nodes=0,
        critic_num_gpus_per_node=0,
        use_critic=False,
        multi_lora=False,
    )
    return resolve_sglang_config_and_scaling(args)


class TestSglangConfigUpdateWeights:
    def test_update_weights_explicit_false(self, tmp_path):
        """Models with update_weights: false should be parsed correctly."""
        path = _write_yaml(
            {
                "sglang": [
                    {
                        "name": "actor",
                        "update_weights": True,
                        "engine_groups": [{"worker_type": "regular", "num_gpus": 4}],
                    },
                    {
                        "name": "ref",
                        "update_weights": False,
                        "model_path": "/path/to/ref",
                        "engine_groups": [{"worker_type": "regular", "num_gpus": 2}],
                    },
                ]
            },
            tmp_path,
        )
        config, _ = _resolve(path, rollout_num_gpus=6)
        assert len(config.models) == 2
        assert config.models[0].name == "actor"
        assert config.models[0].update_weights is True
        assert config.models[1].name == "ref"
        assert config.models[1].update_weights is False
        assert config.models[1].model_path == "/path/to/ref"

    def test_multi_model_total_gpus(self, tmp_path):
        """Group gpu counts should sum across all models."""
        path = _write_yaml(
            {
                "sglang": [
                    {
                        "name": "actor",
                        "server_groups": [{"worker_type": "regular", "num_gpus": 8}],
                    },
                    {
                        "name": "ref",
                        "update_weights": False,
                        "server_groups": [{"worker_type": "regular", "num_gpus": 4}],
                    },
                ]
            },
            tmp_path,
        )
        config, scaling = _resolve(path, rollout_num_gpus=12)
        assert sum(g.num_gpus for groups in scaling.groups.values() for g in groups) == 12


class TestGetModelUrl:
    def test_get_model_url_basic(self):
        """get_model_url should return the correct URL for a named model."""
        from argparse import Namespace

        from miles.rollout.sglang_rollout import get_model_url

        args = Namespace(
            sglang_router_ip="10.0.0.1",
            sglang_router_port=3000,
            sglang_model_routers={
                "actor": ("10.0.0.1", 3000),
                "ref": ("10.0.0.1", 3001),
            },
        )
        assert get_model_url(args, "actor") == "http://10.0.0.1:3000/generate"
        assert get_model_url(args, "ref") == "http://10.0.0.1:3001/generate"
        assert get_model_url(args, "ref", "/v1/chat/completions") == "http://10.0.0.1:3001/v1/chat/completions"

    def test_get_model_url_fallback(self):
        """get_model_url should fall back to default router if model not found."""
        from argparse import Namespace

        from miles.rollout.sglang_rollout import get_model_url

        args = Namespace(
            sglang_router_ip="10.0.0.1",
            sglang_router_port=3000,
            sglang_model_routers={"actor": ("10.0.0.1", 3000)},
        )
        assert get_model_url(args, "unknown") == "http://10.0.0.1:3000/generate"

    def test_get_model_url_no_routers(self):
        """get_model_url should work when sglang_model_routers is left at its parser default."""
        from argparse import Namespace

        from miles.rollout.sglang_rollout import get_model_url

        args = Namespace(
            sglang_router_ip="10.0.0.1",
            sglang_router_port=3000,
            sglang_model_routers=None,
        )
        assert get_model_url(args, "anything") == "http://10.0.0.1:3000/generate"

    @pytest.mark.parametrize("routers", [{"actor": ("10.0.0.1", 3000)}, None])
    def test_strict_get_model_url_refuses_an_unknown_model(self, routers):
        from argparse import Namespace

        from miles.rollout.sglang_rollout import get_model_url
        from miles.utils.retry_utils import NonRetryableError

        args = Namespace(sglang_router_ip="10.0.0.1", sglang_router_port=3000, sglang_model_routers=routers)
        with pytest.raises(NonRetryableError, match=r"no router for model 'ref'; the run's models are \[.*\]"):
            get_model_url(args, "ref", strict=True)

    def test_strict_get_model_url_brackets_an_ipv6_router(self):
        from argparse import Namespace

        from miles.rollout.sglang_rollout import get_model_url

        args = Namespace(
            sglang_router_ip="10.0.0.1", sglang_router_port=3000, sglang_model_routers={"ref": ("::1", 1)}
        )
        assert get_model_url(args, "ref", "", strict=True) == "http://[::1]:1"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
