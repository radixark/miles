"""Build the E2B template every Lite.OSWorld trial starts from: the desktop image plus CUA-Lite's setup and evaluator.

    [E2B_API_URL=...] python examples/experimental/cua/lite_osworld/build_template.py

It takes the E2B key the way the trials do: ``E2B_API_KEY``, else the file ``E2B_API_KEY_FILE`` names, else
``~/.config/e2b/api_key``.

The base is CUA-Lite's Lite.OSWorld desktop image (GNOME, LibreOffice and the other OSWorld apps). On top go CUA-Lite
at /opt/lite-eval/cua-lite with its catalogs and synth assets, OSWorld's evaluators in /opt/lite-eval/venv (bytecode
compiled, CPU torch: a cold import is otherwise about a minute), the held-out tasks' gold files in
/opt/lite-eval/eval_file_cache, and ``sandbox/`` in /opt/lite-eval/recipe with ``run``, the docker shim and the
screenshot command in /opt/lite-eval/bin. Launch with ``HARBOR_ENV_KWARGS='{"prebuilt_template_id": "<name>"}'``.
"""

import argparse
import base64
import json
import pathlib
import sys
import time

from e2b import LogEntry, Template

from miles.rollout.agentic.credentials import PROVIDER_CREDENTIALS, resolve_provider_api_key

IMAGE = "ghcr.io/cua-lite/lite.osworld@sha256:2d51f12e1bff4a8621c3a810cd5399c2c678aafae0db310f757c8c240cf954b1"
CUA_LITE = "2af69268c0573f4c12aac391cc03125e6d5c7974"
OSWORLD = "3b33421192da4de61abe52c8da5f7a8432633837"
# the image's control server, which capture.py imports: a different one may draw the cursor differently
SERVER_SHA256 = "34689294cf1bc080"
START_CMD = (
    "bash -c 'install -d -m 755 /run/user && install -d -m 700 -o user -g user /run/user/1000"
    ' && { grep -qw "$(hostname)" /etc/hosts || echo "127.0.1.1 $(hostname)" >> /etc/hosts; }'
    " && exec /usr/bin/supervisord -c /etc/supervisor/supervisord.conf'"
)
READY_CMD = "test -f /tmp/gnome-ready && curl -s -o /dev/null http://127.0.0.1:5000/terminal"
ROOT = "/opt/lite-eval"
SANDBOX_DIR = pathlib.Path(__file__).resolve().parent / "sandbox"
UV = "/opt/env/bin/uv"


def _put(path: str, data: bytes, mode: str) -> str:
    return f"echo {base64.b64encode(data).decode()} | base64 -d > {path} && chmod {mode} {path}"


def _template() -> Template:
    osworld_dir = f"{ROOT}/cua-lite/lite/gym/envs/lite/osworld"
    env = f"export VIRTUAL_ENV={ROOT}/venv PATH={ROOT}/venv/bin:/opt/env/bin:$PATH"
    recipe = [_put(f"{ROOT}/recipe/{p.name}", p.read_bytes(), "0644") for p in sorted(SANDBOX_DIR.glob("*.py"))] + [
        _put(f"{ROOT}/bin/docker", (SANDBOX_DIR / "docker").read_bytes(), "0755"),
        _put(f"{ROOT}/bin/capture", (SANDBOX_DIR / "capture").read_bytes(), "0755"),
        _put(f"{ROOT}/run", (SANDBOX_DIR / "run").read_bytes(), "0755"),
    ]
    return (
        Template()
        .from_image(IMAGE)
        .run_cmd(
            f"echo '{SERVER_SHA256}' | grep -q \"^$(sha256sum /opt/lite/stdio_server.py | cut -c1-16)$\"", user="root"
        )
        .run_cmd(
            f"mkdir -p {ROOT}/recipe {ROOT}/bin && git clone -q https://github.com/cua-lite/cua-lite.git {ROOT}/cua-lite"
            f" && git -C {ROOT}/cua-lite checkout -q {CUA_LITE}",
            user="root",
        )
        .run_cmd(
            f"{UV} venv -q --python /opt/env/pythons/cpython-3.12.11-linux-x86_64-gnu/bin/python3.12 {ROOT}/venv"
            f" && {env} && {UV} pip install -q --compile-bytecode --torch-backend cpu -e '{ROOT}/cua-lite[gym]'"
            f" 'osworld @ git+https://github.com/cua-lite/OSWorld.git@{OSWORLD}'"
            " 'pandas>=2.0' 'requests>=2.28' 'huggingface_hub>=0.24' 'pyyaml>=6.0' pymupdf==1.28.2",
            user="root",
        )
        .run_cmd(
            f"{env} && cd {ROOT}/cua-lite && bash {osworld_dir}/scripts/utils/assets.sh pull"
            f" && bash {osworld_dir}/scripts/utils/tasks.sh ensure",
            user="root",
        )
        .run_cmd(" && ".join(recipe), user="root")
        .run_cmd(
            f"{env} && cd {ROOT}/recipe && LITE_EVAL_FILE_CACHE={ROOT}/eval_file_cache"
            f" python eval_file_cache.py {osworld_dir}/data/eval.jsonl",
            user="root",
        )
        .run_cmd(
            f"chmod -R a+rX {ROOT}"
            f" && {ROOT}/venv/bin/python -c 'import lite.gym.envs.lite.osworld.main, desktop_env.evaluators.metrics'",
            user="root",
        )
        .set_envs({"VNC_RESOLUTION": "1920x1080"})
        .set_start_cmd(START_CMD, READY_CMD)
    )


def _state(status) -> str:
    value = status.status
    return str(getattr(value, "value", value))  # config-access-exempt: e2b releases return an enum or a plain string


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="miles-lite-osworld")
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--memory-mb", type=int, default=8192)
    args = parser.parse_args()

    # the key the trials use, which the Harbor example may provision as a file the SDK never reads
    spec = PROVIDER_CREDENTIALS["e2b"]
    (key_var,) = spec["key_env_vars"]
    api_key = resolve_provider_api_key(key_var, spec["file_env_var"], spec["default_path"])

    print(f"building {args.name}: {IMAGE}, cua-lite {CUA_LITE}, osworld {OSWORLD}", flush=True)
    started = time.time()
    info = Template.build_in_background(
        _template(), args.name, cpu_count=args.cpu, memory_mb=args.memory_mb, api_key=api_key
    )
    print(f"template {info.template_id} build {info.build_id}", flush=True)
    offset, status = 0, None
    while True:
        time.sleep(10)
        try:
            status = Template.get_build_status(info, logs_offset=offset, api_key=api_key)
        except Exception as e:  # a poll is retried; only the build's own status ends the wait
            print(f"status poll failed, retrying: {type(e).__name__}: {e}", flush=True)
            continue
        entry: LogEntry
        for entry in status.log_entries:
            print(f"[{entry.timestamp:%H:%M:%S}] {entry.message}".rstrip(), flush=True)
        offset += len(status.log_entries)
        if _state(status) in ("ready", "error"):
            break
    print(
        json.dumps(
            {
                "name": args.name,
                "template_id": info.template_id,
                "status": _state(status),
                "seconds": round(time.time() - started),
            }
        ),
        flush=True,
    )
    return 0 if _state(status) == "ready" else 1


if __name__ == "__main__":
    sys.exit(main())
