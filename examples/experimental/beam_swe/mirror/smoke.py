"""Run one real Mirror episode through the OpenEnv WebSocket API."""

import argparse
import asyncio
import base64
import shlex
from pathlib import Path

from tbench2_env import Tbench2Action, Tbench2Env


async def run(args):
    async with Tbench2Env(base_url=args.url, message_timeout_s=2100) as env:
        initial = await env.reset(task_id=args.task_id)
        if not initial.observation.success:
            raise RuntimeError(initial.observation.error)
        command = await env.step(Tbench2Action(command="pwd; git rev-parse HEAD"))
        if not command.observation.success:
            raise RuntimeError("Command smoke failed")
        print(command.observation.output, flush=True)
        if args.patch:
            payload = base64.b64encode(args.patch.read_bytes()).decode("ascii")
            patched = await env.step(
                Tbench2Action(command="printf %s " + shlex.quote(payload) + " | base64 -d | git apply --binary")
            )
            if not patched.observation.success:
                raise RuntimeError("Patch application failed")
        scored = await env.step(Tbench2Action(action_type="evaluate"))
        if not scored.observation.success or not scored.done:
            raise RuntimeError(scored.observation.error)
        if scored.observation.info.get("harness") != "tests/test.sh":
            raise RuntimeError("Unexpected verifier")
        print(f"Task: {args.task_id}; reward: {scored.reward}", flush=True)
        if args.expected_reward is not None and scored.reward != args.expected_reward:
            raise RuntimeError("Unexpected reward")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8003")
    parser.add_argument("--task-id", default="mirror-cli-ba578f6d9150")
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--expected-reward", type=float, choices=(0.0, 1.0))
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
