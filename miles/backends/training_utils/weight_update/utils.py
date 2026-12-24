from miles.backends.training_utils.weight_update.checksum_utils import hash_tensor_sha256


def record_lora_checksums(bucket, checksums) -> None:
    """Accumulate the sha256 checksums the engines verify at end_weight_update."""
    for name, tensor in bucket:
        lora_name, sep, hf_key = name.partition(":")
        # a base resync streams base tensors beside the adapters, and base names may hold ':' (Ergo `<stack>[a:b]`)
        if not sep or lora_name not in checksums:
            continue
        checksums[lora_name][hf_key] = hash_tensor_sha256(tensor)
