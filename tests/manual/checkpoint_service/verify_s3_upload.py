"""Check a finished run's uploads: the newest committed step is in the bucket, all uploaded steps verify, none left open.

    python tests/manual/checkpoint_service/verify_s3_upload.py <--save-upload-uri> <--save dir>

Layer-3 (real scale) runs use it after, e.g.:

    python scripts/run_qwen3_30b_a3b.py --num-nodes 2 --extra-args "\
        --custom-checkpointer-path miles.utils.checkpoint_service.plugin.create_checkpointer \
        --save-upload-uri s3://<bucket>/<prefix> \
        --save-interval 5 --keep-recent-checkpoints 2 --keep-checkpoint-every 20 --async-save"

and read the checkpoint_upload/* metrics (remote_lag_seconds, throughput_bytes_per_s, bytes_pending) from the run.
"""

import sys
from pathlib import Path

from miles.utils.checkpoint_service.manifest import committed_steps
from miles.utils.checkpoint_service.upload.object_store import open_object_store
from miles.utils.checkpoint_service.upload.remote_layout import (
    LEASES_PREFIX,
    find_unverified_objects,
    list_remote_steps,
    read_remote_manifest,
)
from miles.utils.checkpoint_service.upload.retry import Retrier


def main(uri: str, save: str) -> None:
    store = open_object_store(uri, retrier=Retrier())
    local = committed_steps(Path(save))
    remote = list_remote_steps(store)
    print(f"local committed {local}\nremote {sorted(remote.manifests)} tombstoned {sorted(remote.tombstones)}")
    # a step still waiting when a newer one commits is replaced, so only the newest is certain to be uploaded
    problems = (
        [f"the newest committed step {local[-1]} is not in the bucket"] if local[-1] not in remote.manifests else []
    )
    for step in sorted(remote.manifests):
        manifest = read_remote_manifest(store, step)
        size = sum(entry["size"] for entries in manifest["files"].values() for entry in entries)
        bad = find_unverified_objects(store, manifest)
        print(f"step {step}: {size / 1e9:.1f} GB, {'OK' if not bad else f'{len(bad)} unverified'}")
        problems += [f"step {step}: {key} does not match its manifest" for key in bad]
    leases = store.list(LEASES_PREFIX)
    open_uploads = store._client.list_multipart_uploads(Bucket=store._bucket, Prefix=store._prefix).get("Uploads", [])
    print(f"lease objects {len(leases)}, incomplete multipart uploads {len(open_uploads)}")
    problems += [f"incomplete multipart upload {upload['Key']}" for upload in open_uploads]
    print("\n".join(problems) or "all committed steps uploaded and verified")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
