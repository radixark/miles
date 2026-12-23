"""Expand one LIBERO manifest into Miles JSONL, in manifest order.

Each env entry is a product of suite, task_id and trial_id. Numeric axes also
accept comma-separated indices and inclusive ranges such as "0-9,12".
"""

import argparse
import itertools
import json
import re
from pathlib import Path
from typing import Any

BACKEND = "mujoco"
DATASET = "libero"


def _axis(name: str, value: Any) -> list:
    if name != "suite" and isinstance(value, str):
        numbers = []
        for part in value.split(","):
            match = re.fullmatch(r"([0-9]+)(?:\s*-\s*([0-9]+))?", part.strip())
            if not match:
                raise ValueError(f"invalid {name} range: {part!r}")
            first, last = int(match[1]), int(match[2] or match[1])
            if first > last:
                raise ValueError(f"descending {name} range: {part!r}")
            numbers.extend(range(first, last + 1))
        return numbers
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list")
    if name == "suite":
        if any(not isinstance(v, str) or not re.fullmatch(r"libero_[a-z0-9_]+", v) for v in value):
            raise ValueError(f"invalid LIBERO suite: {value!r}")
    elif any(type(v) is not int or v < 0 for v in value):
        raise ValueError(f"{name} requires nonnegative integers")
    return value


def read_episodes(path: Path, *, first: int | None = None) -> list[dict]:
    env = json.loads(path.read_text())["env"]
    episodes = []
    for product in env if isinstance(env, list) else [env]:
        if not isinstance(product, dict) or product.keys() != {"suite", "task_id", "trial_id"}:
            raise ValueError("each env entry must contain exactly suite, task_id and trial_id")
        axes = [_axis(name, value) for name, value in product.items()]
        episodes.extend(dict(zip(product, values, strict=True)) for values in itertools.product(*axes))
    if not episodes:
        raise ValueError("empty episode manifest")
    if first is not None and not 1 <= first <= len(episodes):
        raise ValueError(f"requested {first} episodes, manifest contains {len(episodes)}")
    return episodes[:first]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--interface", choices=("pyrua-coder", "fast-rua", "zap", "pear"), required=True)
    parser.add_argument("--max-turns", type=int, required=True)
    parser.add_argument("--episode-timeout-s", type=int, required=True)
    parser.add_argument("--max-cells", type=int)
    parser.add_argument("--first", type=int)
    args = parser.parse_args()

    settings = dict(
        interface=args.interface,
        backend=BACKEND,
        dataset=DATASET,
        max_turns=args.max_turns,
        episode_timeout_s=args.episode_timeout_s,
    )
    if args.max_cells is not None:
        settings["max_cells"] = args.max_cells
    episodes = read_episodes(args.manifest, first=args.first)
    with args.out.open("w") as out:
        for episode in episodes:
            scene = f"{episode['suite']}/{episode['task_id']}"
            seed = episode["trial_id"]
            metadata = dict(settings, scene=scene, seed=seed, data_source=episode["suite"])
            print(json.dumps({"prompt": f"{scene} trial {seed}", "metadata": metadata}), file=out)
    print(f"{len(episodes)} episodes -> {args.out}")


if __name__ == "__main__":
    main()
