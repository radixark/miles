import json

import pytest
from tests.utils.gpu_delta import assert_gpu_delta_performance

LIMITS = dict(max_prepare_s=0.6, max_pause_s=0.07, max_apply_and_resume_s=0.1, max_encoding_stage_wall_s=0.75)
FAST = dict(prepare_s=0.2, pause_s=0.03, apply_and_resume_s=0.04, encoding_stage_wall_s=0.3)
STALLED = dict(prepare_s=2.0, pause_s=0.115, apply_and_resume_s=0.127, encoding_stage_wall_s=5.7)


def _write_report(path, timings):
    """One engine of two ranks and one encoding owner, with one warm update per entry of ``timings``."""
    updates, encoding_updates = [], {}
    for version, timing in enumerate(timings, start=3):
        ranks = [
            {
                "rank": rank,
                "prepare_s": timing["prepare_s"],
                "arena_resized": False,
                "pause_s": timing["pause_s"],
                "apply_kernel_cache_misses": 0,
            }
            for rank in ("r0", "r1")
        ]
        engines = [{"engine": "e0", "apply_and_resume_s": timing["apply_and_resume_s"]}]
        updates.append({"version": version, "codec": "gap-zstd", "ranks": ranks, "engines": engines})
        owner = {
            "owner_rank": 0,
            "nonempty": True,
            "warm": True,
            "encoding_stage_wall_s": timing["encoding_stage_wall_s"],
        }
        encoding_updates[version] = {"codec": "gap-zstd", "owners": [owner]}
    last_version = 2 + len(timings)
    report = {
        "last_version": last_version,
        "engines": {"e0": {"ranks": ["r0", "r1"], "dp_tp_ranks": [[0, 0], [0, 1]], "version": last_version}},
        "ordinary_codec": "gap-zstd",
        "updates": updates,
        "encoding_updates": encoding_updates,
    }
    path.write_text(json.dumps(report))
    return path


@pytest.mark.parametrize("timings", [[STALLED, FAST], [FAST, STALLED]])
def test_gate_accepts_one_stalled_update(tmp_path, timings):
    assert_gpu_delta_performance(_write_report(tmp_path / "report.json", timings), **LIMITS)


@pytest.mark.parametrize(
    ("metric", "message"),
    [
        ("prepare_s", "steady warm prepare_s"),
        ("pause_s", "warm pause_s"),
        ("apply_and_resume_s", "warm engine apply/resume"),
        ("encoding_stage_wall_s", "warm encoding_stage_wall_s"),
    ],
)
def test_gate_rejects_a_metric_slow_in_every_update(tmp_path, metric, message):
    slow = {**FAST, metric: STALLED[metric]}
    with pytest.raises(AssertionError, match=message):
        assert_gpu_delta_performance(_write_report(tmp_path / "report.json", [slow, slow]), **LIMITS)
