"""Unit tests for multi-tier static microbatch length buckets (`--titan-length-buckets`)."""

from types import SimpleNamespace

import pytest
import torch
from tests.fast.backends.test_torchtitan import (  # noqa: F401
    _args,
    _checkpoint_dir,
    _config_args,
    _tpu_args,
    on_tpu,
    single_gpu_dims,
)

from miles import platforms
from miles.backends.torchtitan_utils.arguments import build_torchtitan_parser, validate_torchtitan_args
from miles.backends.torchtitan_utils.compile_warmup import warmup_shard


def test_parser_defaults_length_buckets_to_none_and_parses_ints():
    parser = build_torchtitan_parser()
    assert parser.parse_args([]).titan_length_buckets is None

    parsed = parser.parse_args(["--titan-length-buckets", "4096", "8192", "16384"])
    assert parsed.titan_length_buckets == [4096, 8192, 16384]

    with pytest.raises(SystemExit):
        parser.parse_args(["--titan-length-buckets"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--titan-length-buckets", "not-an-int"])


def test_length_buckets_validation_rejects_invalid_and_accepts_aligned_configs(monkeypatch, request):
    monkeypatch.setattr(torch, "__version__", "2.14.0")

    # Default None preserves existing behavior unchanged.
    validate_torchtitan_args(_args(titan_length_buckets=None))

    with pytest.raises(ValueError, match="at least one"):
        validate_torchtitan_args(_args(titan_length_buckets=[]))
    with pytest.raises(ValueError, match="positive"):
        validate_torchtitan_args(_args(titan_length_buckets=[0, 4096]))
    with pytest.raises(ValueError, match="positive"):
        validate_torchtitan_args(_args(titan_length_buckets=[-1024, 4096]))
    with pytest.raises(ValueError, match="exceeds --seq-length 8192"):
        validate_torchtitan_args(_args(seq_length=8192, titan_length_buckets=[4096, 16384]))
    with pytest.raises(ValueError, match="pipeline parallelism"):
        validate_torchtitan_args(_args(pipeline_model_parallel_size=2, titan_length_buckets=[4096, 8192]))
    with pytest.raises(ValueError, match="multiple of 128"):
        validate_torchtitan_args(_args(titan_length_buckets=[1000, 4096]))
    with pytest.raises(ValueError, match="divisible by cp \\* tp"):
        validate_torchtitan_args(
            _args(seq_length=6144, max_seq_len=6144, context_parallel_size=3, titan_length_buckets=[2048, 6144])
        )
    with pytest.raises(ValueError, match="divisible by cp \\* tp"):
        validate_torchtitan_args(
            _args(
                seq_length=6144,
                max_seq_len=6144,
                context_parallel_size=2,
                tensor_model_parallel_size=3,
                titan_length_buckets=[2048, 6144],
            )
        )

    # Valid on dynamic-shape platform (aligned with _FLEX_BLOCK=128 and cp*tp).
    validate_torchtitan_args(_args(seq_length=8192, titan_length_buckets=[2048, 4096, 8192]))

    # Fixed-shape platform (TPU) requires FLASH_ATTENTION_BLOCK=1024 alignment and FP8 16-row alignment.
    request.getfixturevalue("on_tpu")
    validate_torchtitan_args(_tpu_args(seq_length=16384, max_seq_len=16384, titan_length_buckets=[4096, 8192, 16384]))
    # Unsorted / duplicate entries are accepted and normalized to a sorted deduplicated tuple in config.
    validate_torchtitan_args(_tpu_args(seq_length=16384, max_seq_len=16384, titan_length_buckets=[8192, 4096, 8192]))
    with pytest.raises(ValueError, match="multiple of 1024"):
        validate_torchtitan_args(_tpu_args(seq_length=8192, titan_length_buckets=[1536, 4096]))
    with pytest.raises(ValueError, match="multiple of 16"):
        validate_torchtitan_args(
            _tpu_args(
                seq_length=4096,
                max_seq_len=4096,
                context_parallel_size=128,
                titan_fp8_recipe="rowwise",
                titan_length_buckets=[1024, 4096],
            )
        )


def test_build_trainer_config_normalizes_length_buckets(tmp_path, single_gpu_dims, on_tpu):  # noqa: F811
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.config import build_trainer_config

    hf = _checkpoint_dir(tmp_path, tie_word_embeddings=False)
    default_cfg = build_trainer_config(
        _config_args(seq_length=8192), hf_assets_path=hf, lr_total_steps=1, dump_subdir="actor"
    )
    assert default_cfg.length_buckets == ()

    bucketed_cfg = build_trainer_config(
        _config_args(seq_length=16384, titan_length_buckets=[8192, 4096, 8192]),
        hf_assets_path=hf,
        lr_total_steps=1,
        dump_subdir="actor",
    )
    assert bucketed_cfg.length_buckets == (4096, 8192)


def test_neuron_moe_validates_every_length_bucket(tmp_path, single_gpu_dims, monkeypatch):  # noqa: F811
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.config import build_trainer_config

    monkeypatch.setattr(platforms.current_platform, "grouped_mm", False)
    monkeypatch.setattr(platforms.current_platform, "flex_attention", False)
    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", False)
    monkeypatch.setattr(platforms.current_platform, "compile_backend", "inductor")
    monkeypatch.setattr(platforms, "IS_TPU", False)

    hf = _checkpoint_dir(tmp_path, tie_word_embeddings=False)
    with pytest.raises(ValueError, match="--titan-length-buckets entry 4096 must be a multiple of 8192"):
        build_trainer_config(
            _config_args(
                titan_model_name="glm4_moe_lite",
                titan_model_flavor="4layer",
                seq_length=16384,
                titan_length_buckets=[4096, 8192, 16384],
            ),
            hf_assets_path=hf,
            lr_total_steps=1,
            dump_subdir="actor",
        )


def test_padded_length_selects_smallest_covering_bucket_and_preserves_defaults(monkeypatch):
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.trainer import TitanTrainer

    trainer = SimpleNamespace(
        parallelism=SimpleNamespace(pp_enabled=False, cp_enabled=False),
        config=SimpleNamespace(training=SimpleNamespace(max_context_length=16384), length_buckets=(4096, 8192, 16384)),
    )

    # Dynamic-shape platform ignores length_buckets.
    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", True)
    assert TitanTrainer.padded_length(trainer, 2500) == 2500

    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", False)
    for n_tokens, expected in [
        (1, 4096),
        (4096, 4096),
        (4097, 8192),
        (8192, 8192),
        (8193, 16384),
        (16384, 16384),
    ]:
        assert TitanTrainer.padded_length(trainer, n_tokens) == expected

    with pytest.raises(ValueError, match="exceeds --seq-length 16384"):
        TitanTrainer.padded_length(trainer, 16385)

    # When largest configured bucket is below max_context_length, fall back to max_context_length.
    trainer.config.length_buckets = (4096, 8192)
    assert TitanTrainer.padded_length(trainer, 3000) == 4096
    assert TitanTrainer.padded_length(trainer, 6000) == 8192
    assert TitanTrainer.padded_length(trainer, 9000) == 16384
    assert TitanTrainer.padded_length(trainer, 16384) == 16384
    with pytest.raises(ValueError, match="exceeds --seq-length 16384"):
        TitanTrainer.padded_length(trainer, 16385)

    # Empty length_buckets keeps single-shape behavior.
    trainer.config.length_buckets = ()
    assert TitanTrainer.padded_length(trainer, 1) == 16384

    # PP always pads to max_context_length.
    trainer.config.length_buckets = (4096, 8192, 16384)
    trainer.parallelism.pp_enabled = True
    assert TitanTrainer.padded_length(trainer, 100) == 16384


def test_configure_fixed_shape_compile_scales_recompile_limit_by_active_buckets(monkeypatch):
    pytest.importorskip("torchtitan")
    from miles.backends.torchtitan_utils.trainer import TitanTrainer

    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", False)
    trainer = SimpleNamespace(
        config=SimpleNamespace(
            training=SimpleNamespace(max_context_length=16384),
            true_on_policy=False,
            length_buckets=(4096, 8192, 16384),
            activation_remat=None,
        )
    )

    with torch._dynamo.config.patch(recompile_limit=1, accumulated_recompile_limit=1, automatic_dynamic_shapes=True):
        TitanTrainer.configure_fixed_shape_compile(trainer, num_passes=2)
        assert not torch._dynamo.config.automatic_dynamic_shapes
        # 2 block variants * 2 passes * 3 active buckets
        assert torch._dynamo.config.recompile_limit == 2 * 2 * 3
        assert torch._dynamo.config.accumulated_recompile_limit == 2 * 2 * 3

        # Activation remat adds a recompute pass per bucket: 2 * (2 + 1) * 3 = 18.
        trainer.config.activation_remat = object()
        TitanTrainer.configure_fixed_shape_compile(trainer, num_passes=2)
        assert torch._dynamo.config.recompile_limit == 2 * 3 * 3
        trainer.config.activation_remat = None

        # Fallback to max_context_length still counts as a 3rd active shape.
        trainer.config.length_buckets = (4096, 8192)
        TitanTrainer.configure_fixed_shape_compile(trainer, num_passes=3)
        assert torch._dynamo.config.recompile_limit == 2 * 3 * 3

        # true_on_policy has 3 block variants per pass per bucket.
        trainer.config.true_on_policy = True
        TitanTrainer.configure_fixed_shape_compile(trainer, num_passes=2)
        assert torch._dynamo.config.recompile_limit == 3 * 2 * 3


def test_warmup_shard_supports_target_tokens_for_higher_buckets():
    default = warmup_shard(4)
    assert default["total_lengths"] == [2, 2, 2, 2]
    assert default["response_lengths"] == [1, 1, 1, 1]

    higher = warmup_shard(4, routed_experts_shape=(2, 8), target_tokens=4097)
    assert higher["total_lengths"] == [4097, 2, 2, 2]
    assert higher["response_lengths"] == [4096, 1, 1, 1]
    assert [len(t) for t in higher["tokens"]] == [4097, 2, 2, 2]
    assert [len(m) for m in higher["loss_masks"]] == [4096, 1, 1, 1]
    assert [r.shape for r in higher["rollout_routed_experts"]] == [(4096, 2, 8), (1, 2, 8), (1, 2, 8), (1, 2, 8)]


def test_actor_compile_warmup_warms_every_active_bucket(monkeypatch, titan_actor_module):
    shards: list[dict] = []
    actor = titan_actor_module.TorchtitanTrainRayActor.__new__(titan_actor_module.TorchtitanTrainRayActor)
    actor.args = SimpleNamespace(
        backend=SimpleNamespace(global_batch_size=16, num_layers=2),
        use_rollout_routing_replay=False,
    )
    actor.model_parts = []
    actor.trainer = SimpleNamespace(active_length_buckets=lambda: (4096, 8192, 16384))
    actor._compile_warmup_passes = shards.append
    monkeypatch.setattr(
        titan_actor_module,
        "get_parallel_state",
        lambda: SimpleNamespace(effective_dp=SimpleNamespace(size=4)),
    )

    actor._compile_warmup()

    assert len(shards) == 3
    assert [sum(shard["total_lengths"]) for shard in shards] == [8, 4103, 8199]
    assert [shard["total_lengths"][0] for shard in shards] == [2, 4097, 8193]
