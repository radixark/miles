#!/usr/bin/env bash
set -euo pipefail
image="${1:?Pass the Miles image tag or digest}"
docker run --rm --entrypoint python "$image" -c '
from miles.tinker.core.input_validation import validate_batch_payload
from miles.tinker.core.types import CommandOp, GatewayConfig
from miles.tinker.server.encoding import build_datum
row = build_datum([1] * 79, {"value": [0.5]}, 0, "custom")
config = GatewayConfig(base_model="test", n_slots=1, checkpoint_root="/tmp", vocab_size=100, exports_tinker_names=False, chess_value_head=True)
validate_batch_payload(CommandOp.FORWARD_BACKWARD, {"loss_fn": "custom", "loss_fn_config": {"name": "chess_value"}, "datums": [row]}, config)
assert row["chess_value"] == [0.5]
print("chess_value admission passed")
'
