import torch
from tests.ci.ci_register import register_cpu_ci

from miles.backends.training_utils.weight_update.checksum_utils import hash_tensor_sha256
from miles.backends.training_utils.weight_update.utils import record_lora_checksums

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["weight-update"])


def test_base_slab_names_beside_adapters_are_not_recorded():
    adapter = torch.ones(2, 3)
    bucket = [
        ("layers.1.feed_forward.up_proj[0:16]", torch.zeros(16, 4, 4)),
        ("layers.1.attention.wo.weight", torch.zeros(4, 4)),
        ("default:layers.1.attention.wo.lora_A.weight", adapter),
    ]
    checksums = {"default": {}}

    record_lora_checksums(bucket, checksums)

    assert checksums == {"default": {"layers.1.attention.wo.lora_A.weight": hash_tensor_sha256(adapter)}}


def test_adapter_key_with_colon_keeps_the_rest_of_the_name():
    adapter = torch.ones(2, 3)
    checksums = {"default": {}}

    record_lora_checksums([("default:layers.1.feed_forward.up_proj[0:16].lora_A", adapter)], checksums)

    assert checksums == {"default": {"layers.1.feed_forward.up_proj[0:16].lora_A": hash_tensor_sha256(adapter)}}
