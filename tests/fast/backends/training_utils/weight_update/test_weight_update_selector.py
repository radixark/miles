"""The weight-update selector follows whether the trainer trains MTP layers, on every backend."""

from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-b-cpu", labels=["weight-update"])

import pytest

from miles.backends.training_utils.weight_update.session import weight_update_selector


@pytest.mark.parametrize(("enable_mtp_training", "selector"), [(True, "all"), (False, "target")])
def test_a_draft_is_synced_only_when_the_trainer_trains_mtp_layers(enable_mtp_training: bool, selector: str) -> None:
    """FSDP and torchtitan reject --enable-mtp-training, so their drafts are always left out."""
    assert weight_update_selector(enable_mtp_training=enable_mtp_training) == selector
