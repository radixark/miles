"""Reusable GPU-delta publication and warm-update performance checks for E2E tests.

Register ``tests.utils.gpu_delta.assert_gpu_delta_weights_changed`` via
``--custom-update-weight-post-write-path`` to verify stream continuity and non-empty
learned deltas while recording warm receiver/encoder timings to
``<update_weight_disk_dir>/ci-performance.json``. Call
``check_gpu_delta_performance(...)`` after ``execute_train`` to enforce the warm
performance bounds.
"""

import argparse
import json
import shlex
from pathlib import Path

_REPORT_FILENAME = "ci-performance.json"


def _install_gpu_delta_performance_check(args):
    from miles.backends.training_utils.weight_update.protocols.gpu_delta import session
    from miles.utils.gpu_delta.publication import configured_codec

    activate = session.activate_publication
    ordinary_codec = configured_codec()
    seen, engines, updates = set(), {}, []
    encoding_seen, encoding_updates = set(), {}
    report_path = Path(args.update_weight_disk_dir) / _REPORT_FILENAME

    async def checked_activate(clients, cohort, publication, session_id=None, weight_version=None, **kwargs):
        result = await activate(clients, cohort, publication, session_id, weight_version, **kwargs)
        receipts = result["resumed_receipts"]
        codec, version = publication["codec"], publication["target_version"]
        for group in cohort.participants:
            engines[group[0]["engine_id"]] = {
                "ranks": [r["rank_id"] for r in group],
                "dp_tp_ranks": sorted([r["dp_rank"], r["tp_rank"]] for r in group),
                "version": version,
            }
        warm = []
        for receipt in receipts:
            rank = receipt["identity"]["rank_id"]
            timing = receipt["result"]["timings"]
            # No-op publications do not warm the compressed path or satisfy its performance gate.
            if timing["compressed_batches"] > 0:
                key = rank, codec
                if key in seen and version > 1:
                    scheduler = receipt["scheduler_timing"]
                    warm.append(
                        {
                            "rank": rank,
                            "prepare_s": timing["host_prepare_s"],
                            "pause_s": (scheduler["resumed_ns"] - scheduler["pause_started_ns"]) / 1e9,
                            "apply_kernel_cache_misses": timing["apply_kernel_cache_misses"],
                        }
                    )
                seen.add(key)
        if warm:
            warm_ranks = {rank["rank"] for rank in warm}
            warm_engines = [
                {
                    "engine": timing["engine_id"],
                    # Adjacent tokenizer spans include all-TP acknowledgement before admission reopens.
                    "apply_and_resume_s": timing["apply_s"] + timing["resume_s"],
                }
                for timing in result["engine_timings"]
                if set(engines[timing["engine_id"]]["ranks"]).issubset(warm_ranks)
            ]
            updates.append({"version": version, "codec": codec, "ranks": warm, "engines": warm_engines})
        if (
            codec == ordinary_codec
            and version > 1
            and version not in encoding_updates
            and "producer_metrics" in publication
        ):
            owners = []
            for owner in publication["producer_metrics"]:
                key = owner["owner_rank"], codec
                nonempty = (
                    owner["encoder_batches"] > 0 and owner["changed_bytes"] > 0 and owner["matrix_payload_bytes"] > 0
                )
                owners.append(
                    {
                        "owner_rank": owner["owner_rank"],
                        "nonempty": nonempty,
                        "warm": nonempty and key in encoding_seen,
                        # Sequential measured stages, not pure compressor time. Includes
                        # H2D/XOR, metadata waits (including export dependencies), and final D2H.
                        "encoding_stage_wall_s": owner["encode_tensor_wall_sum_s"] + owner["finalize_wall_s"],
                    }
                )
                if nonempty:
                    encoding_seen.add(key)
            encoding_updates[version] = {"codec": codec, "owners": owners}
        # This runs after every engine in the cohort resumed, outside measured prepare/pause.
        report_path.write_text(
            json.dumps(
                {
                    "last_version": args.num_rollout,
                    "engines": engines,
                    "ordinary_codec": ordinary_codec,
                    "updates": updates,
                    "encoding_updates": encoding_updates,
                },
                allow_nan=False,
            )
        )
        return result

    # The protocol resolves this module function at activation time. Install only in this CI trainer.
    session.activate_publication = checked_activate


def assert_gpu_delta_weights_changed(args, version_dir, _rollout_engines):
    """Reject a successful-looking E2E whose learned publications were all no-ops."""
    import torch.distributed as dist

    from miles.utils.gpu_delta.publication import read_publication_metadata

    # The trainer also runs this hook for recovery, checkpoint and eval publications.
    if dist.get_rank() != 0 or not Path(version_dir).name.startswith("weight_v"):
        return
    version_dir = Path(version_dir)
    current = json.loads((version_dir / "manifest.json").read_text())
    if current["target_version"] == 1:
        _install_gpu_delta_performance_check(args)
    # E2E publishes once at startup and between rollouts, independently of optimizer steps.
    startup_publications = 1
    last_version = startup_publications + args.num_rollout - 1
    if current["target_version"] != last_version:
        return
    changed_bytes = []
    for version in range(1, last_version + 1):
        manifest = read_publication_metadata(version_dir.parent / f"weight_v{version:06d}/manifest.json")
        assert manifest["stream_id"] == current["stream_id"]
        assert manifest["base_version"] == version - 1 and manifest["target_version"] == version
        if version > startup_publications:
            changed_bytes.append(sum(tensor["changed_bytes"] for tensor in manifest["tensors"]))
    assert any(count > 0 for count in changed_bytes), (
        f"GPU-delta E2E produced only no-op learned publications: {changed_bytes}. "
        "Version changes alone do not exercise a learned weight delta."
    )
    print(f"GPU-delta E2E learned publication changed bytes: {changed_bytes}", flush=True)


def assert_gpu_delta_performance(
    report_path,
    max_prepare_s,
    max_pause_s,
    max_apply_and_resume_s,
    max_encoding_stage_wall_s,
):
    report = json.loads(Path(report_path).read_text())
    engines = report["engines"]
    assert engines, "GPU-delta CI did not observe any rollout engine"
    current_ranks = set()
    for engine in engines.values():
        assert engine["version"] == report["last_version"]
        assert engine["ranks"]
        dp_ranks = sorted({dp for dp, _ in engine["dp_tp_ranks"]})
        tp_ranks = sorted({tp for _, tp in engine["dp_tp_ranks"]})
        assert dp_ranks == list(range(len(dp_ranks))) and tp_ranks == list(range(len(tp_ranks)))
        assert engine["dp_tp_ranks"] == [[dp, tp] for dp in dp_ranks for tp in tp_ranks]
        assert len(set(engine["ranks"])) == len(engine["ranks"])
        current_ranks.update(engine["ranks"])
    assert current_ranks
    missing = current_ranks - {
        rank["rank"]
        for update in report["updates"]
        if update["codec"] == report["ordinary_codec"]
        for rank in update["ranks"]
    }
    assert not missing, f"GPU-delta CI has no nonempty warm ordinary-codec update for {len(missing)} current ranks"
    warm = [rank for update in report["updates"] for rank in update["ranks"]]
    assert warm, "GPU-delta CI did not validate any nonempty warm update"
    assert all(
        rank["apply_kernel_cache_misses"] == 0 for rank in warm
    ), "GPU-delta CI warm updates must reuse the prepared Triton kernels"
    for name, limit in (("prepare_s", max_prepare_s), ("pause_s", max_pause_s)):
        failures = [rank[name] for rank in warm if not 0 <= rank[name] < limit]
        assert not failures, f"GPU-delta CI warm {name} must be <{limit}s; violations={failures}"
    warm_engines = [engine for update in report["updates"] for engine in update["engines"]]
    assert set(engines) == {
        engine["engine"] for engine in warm_engines
    }, "GPU-delta CI requires warm all-TP apply/resume timing for every engine"
    failures = [
        engine["apply_and_resume_s"]
        for engine in warm_engines
        if not 0 <= engine["apply_and_resume_s"] < max_apply_and_resume_s
    ]
    assert (
        not failures
    ), f"GPU-delta CI warm engine apply/resume must be <{max_apply_and_resume_s}s; violations={failures}"
    owners = [owner for update in report["encoding_updates"].values() for owner in update["owners"]]
    nonempty_owners = {owner["owner_rank"] for owner in owners if owner["nonempty"]}
    warm_owners = [owner for owner in owners if owner["warm"]]
    assert nonempty_owners and nonempty_owners == {
        owner["owner_rank"] for owner in warm_owners
    }, "GPU-delta CI requires nonempty warm ordinary encoding for every matrix-producing owner"
    failures = [
        owner["encoding_stage_wall_s"]
        for owner in warm_owners
        if not 0 <= owner["encoding_stage_wall_s"] < max_encoding_stage_wall_s
    ]
    assert (
        not failures
    ), f"GPU-delta CI warm encoding_stage_wall_s must be <{max_encoding_stage_wall_s}s; violations={failures}"
    print(
        f"GPU-delta CI warm ranks={len(current_ranks)} checks={len(warm)} "
        f"prepare_max_s={max(rank['prepare_s'] for rank in warm)} "
        f"scheduler_pause_max_s={max(rank['pause_s'] for rank in warm)} "
        f"engine_apply_and_resume_max_s={max(engine['apply_and_resume_s'] for engine in warm_engines)} "
        f"encoding_owners={len(nonempty_owners)} "
        f"encoding_stage_wall_max_s={max(owner['encoding_stage_wall_s'] for owner in warm_owners)}",
        flush=True,
    )


def check_gpu_delta_performance(
    backend,
    disk_dir,
    max_prepare_s,
    max_pause_s,
    max_apply_and_resume_s,
    max_encoding_stage_wall_s,
):
    report_path = Path(disk_dir) / _REPORT_FILENAME
    cmd = [
        "python",
        "-m",
        "tests.utils.gpu_delta",
        "--report",
        str(report_path),
        "--max-prepare-s",
        str(max_prepare_s),
        "--max-pause-s",
        str(max_pause_s),
        "--max-apply-and-resume-s",
        str(max_apply_and_resume_s),
        "--max-encoding-stage-wall-s",
        str(max_encoding_stage_wall_s),
    ]
    backend.exec_command_cpu(shlex.join(cmd))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate GPU-delta E2E warm performance report.")
    parser.add_argument("--report", required=True)
    parser.add_argument("--max-prepare-s", type=float, required=True)
    parser.add_argument("--max-pause-s", type=float, required=True)
    parser.add_argument("--max-apply-and-resume-s", type=float, required=True)
    parser.add_argument("--max-encoding-stage-wall-s", type=float, required=True)
    args = parser.parse_args(argv)
    assert_gpu_delta_performance(
        args.report,
        max_prepare_s=args.max_prepare_s,
        max_pause_s=args.max_pause_s,
        max_apply_and_resume_s=args.max_apply_and_resume_s,
        max_encoding_stage_wall_s=args.max_encoding_stage_wall_s,
    )


if __name__ == "__main__":
    main()
