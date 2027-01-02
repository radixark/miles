from typing import Any

import pytest

from miles.utils.audit_utils.checksum_utils import describe_inference_engine_layout, merge_inference_engine_ranks


def _engine_body(*, success: bool, ranks: list[dict[str, Any]] | None) -> dict[str, Any]:
    body: dict[str, Any] = {"success": success, "message": "ok"}
    if ranks is not None:
        body["ranks"] = ranks
    return body


def _rank(rank: int, checksums: dict[str, str]) -> dict[str, Any]:
    return {"checksums": checksums, "parallelism_info": [{"role": "target", "rank": rank}]}


class TestMergeInferenceEngineRanks:
    def test_single_engine_single_rank(self) -> None:
        """One engine with one rank yields one prefixed checksum dict."""
        result = _engine_body(success=True, ranks=[_rank(0, {"w": "aaa"})])
        assert merge_inference_engine_ranks(result) == {"rank0/w": "aaa"}

    def test_multi_rank_merged_with_rank_prefix(self) -> None:
        """Multiple ranks of one engine merge into one dict, prefixed by rank to avoid clobber."""
        result = _engine_body(success=True, ranks=[_rank(0, {"w": "r0"}), _rank(1, {"w": "r1"})])
        assert merge_inference_engine_ranks(result) == {"rank0/w": "r0", "rank1/w": "r1"}

    def test_ranks_out_of_order_sorted_by_parallelism_rank(self) -> None:
        """Ranks arriving out of order (zmq) are sorted by parallelism rank deterministically."""
        out_of_order = _engine_body(success=True, ranks=[_rank(1, {"w": "r1"}), _rank(0, {"w": "r0"})])
        in_order = _engine_body(success=True, ranks=[_rank(0, {"w": "r0"}), _rank(1, {"w": "r1"})])
        assert merge_inference_engine_ranks(out_of_order) == merge_inference_engine_ranks(in_order)

    def test_engine_failure_fails_loud(self) -> None:
        """An engine reporting success=False fails loud rather than silently dropping it."""
        result = _engine_body(success=False, ranks=[_rank(0, {"w": "aaa"})])
        with pytest.raises(AssertionError, match="reported failure"):
            merge_inference_engine_ranks(result)

    def test_engine_without_ranks_fails_loud(self) -> None:
        """A success body with no ranks fails loud (nothing to compare)."""
        result = _engine_body(success=True, ranks=None)
        with pytest.raises(AssertionError, match="no ranks"):
            merge_inference_engine_ranks(result)

    def test_multi_role_parallelism_info_collapses_to_one_gpu_rank(self) -> None:
        """Per-role parallelism_info (target + draft) sharing a GPU rank uses that single rank."""
        rank_info = {
            "checksums": {"w": "aaa"},
            "parallelism_info": [{"role": "target", "rank": 0}, {"role": "draft", "rank": 0}],
        }
        result = _engine_body(success=True, ranks=[rank_info])
        assert merge_inference_engine_ranks(result) == {"rank0/w": "aaa"}

    def test_parallelism_info_rank_disagreement_fails_loud(self) -> None:
        """Roles reporting different GPU ranks for one engine rank is a contract violation."""
        rank_info = {
            "checksums": {"w": "aaa"},
            "parallelism_info": [{"role": "target", "rank": 0}, {"role": "draft", "rank": 1}],
        }
        result = _engine_body(success=True, ranks=[rank_info])
        with pytest.raises(AssertionError, match="one GPU rank"):
            merge_inference_engine_ranks(result)


def test_the_layout_is_the_split_of_the_target_model() -> None:
    """A draft may run on fewer ranks than its target, so its sizes do not describe the engine."""
    sizes = {"rank": 0, "tp_rank": 0, "dp_rank": 0, "pp_rank": 0}
    draft = {"role": "draft", **sizes, "tp_size": 4, "dp_size": 2, "pp_size": 1}
    target = {"role": "target", **sizes, "tp_size": 4, "dp_size": 2, "pp_size": 2}
    body = _engine_body(success=True, ranks=[{"checksums": {"w": "aaa"}, "parallelism_info": [draft, target]}])

    assert describe_inference_engine_layout(body) == "tp4-dp2-pp2"
