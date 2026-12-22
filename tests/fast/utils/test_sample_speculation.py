from types import SimpleNamespace

import pytest

from miles.utils.types import Sample

_SPEC_COUNTERS = {"spec_verify_ct": 2, "spec_num_correct_drafts": 3, "spec_num_proposed_drafts": 4}


class TestSampleSpeculation:
    @pytest.mark.parametrize(
        ("counters", "spec_info"),
        [(_SPEC_COUNTERS, Sample.SpecInfo(6, 8, 4, 10)), ({}, Sample.SpecInfo())],
        ids=["speculative", "plain"],
    )
    def test_the_response_alone_decides_whether_speculative_counters_accumulate(
        self, counters: dict[str, int], spec_info: Sample.SpecInfo
    ) -> None:
        """The launch config is not consulted: an external engine may speculate without miles being told."""
        sample = Sample(tokens=[1, 2, 3, 4, 5])
        meta = {
            "finish_reason": {"type": "stop"},
            "completion_tokens": 5,
            "prompt_tokens": 10,
            "cached_tokens": 2,
            **counters,
        }

        sample.update_from_meta_info(SimpleNamespace(), meta)
        sample.update_from_meta_info(SimpleNamespace(), meta)

        assert sample.spec_info == spec_info
        assert sample.prefix_cache_info.cached_tokens == 4
        assert sample.prefix_cache_info.total_prompt_tokens == 20
        assert sample.status == Sample.Status.COMPLETED
