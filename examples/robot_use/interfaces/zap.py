"""Visual ZAP. Model-selected text queries and absolute motion in the Panda base frame."""

import math
from pathlib import Path

import numpy as np

PROMPT = Path(__file__).with_suffix(".md").read_text().strip()


def parse(call, current):
    """Return either replacement queries or a PEAR delta action in centimetres and radians."""
    tool = call.get("tool")
    if tool == "change_query":
        queries = call.get("queries")
        if set(call) != {"tool", "queries"} or not isinstance(queries, list) or not 1 <= len(queries) <= 12:
            raise ValueError("change_query takes a list of 1 to 12 queries")
        if any(not isinstance(q, str) or not 1 <= len(q.strip()) <= 40 or "#" in q for q in queries):
            raise ValueError("each query needs 1 to 40 characters without #")
        return list(dict.fromkeys(q.strip() for q in queries))

    args = {k: v for k, v in call.items() if k != "tool"}
    if any(type(v) not in (int, float) or not -1e308 <= v <= 1e308 for v in args.values()):
        raise ValueError("motion arguments must be finite numbers")
    arm = dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), 0.0)
    width = 0.0
    if tool == "move_to":
        if not {"x", "y", "z"} <= args.keys() <= arm.keys():
            raise ValueError("move_to needs x, y, z and optionally roll, pitch, yaw")
        for key, value in args.items():
            if key in ("x", "y", "z"):
                if abs(value) > 200:
                    raise ValueError("move_to positions must be within 200 cm of the base")
                arm[key] = value - current[key]
            else:
                arm[key] = math.remainder(value - current[key], math.tau)
    elif tool == "set_gripper":
        if set(args) != {"opening"} or args["opening"] not in (0, 1):
            raise ValueError("set_gripper needs opening 0 or 1")
        width = 1.0 if args["opening"] else -1.0
    else:
        raise ValueError("choose change_query, move_to or set_gripper")
    return {"arm": arm, "gripper": {"width": width}}


def objects(queries, views, masks):
    """Use measured depth only under the selected masks. Fuse nearby detections across views."""
    from pyrualean.hosts.libero_scene import world_map

    result = {}
    points = {}
    for query in queries:
        boxes = []
        for camera, view in views.items():
            found = masks.segment(view["color"], text_prompt=query, min_score=0.2)
            if not found.found or found.mask is None:
                continue
            if camera not in points:
                points[camera] = world_map(view)
            xyz = points[camera][found.mask]
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
            if len(xyz) < 40:
                continue
            low, high = np.percentile(xyz * 100, [2, 98], axis=0)
            for i, (a, b) in enumerate(boxes):
                if np.all(low <= b + 3) and np.all(high >= a - 3):
                    boxes[i] = np.minimum(a, low), np.maximum(b, high)
                    break
            else:
                boxes.append((low, high))
        for index, (low, high) in enumerate(boxes, 1):
            center = ((low + high) / 2).round(1).tolist()
            result[f"{query}#{index}"] = {
                **dict(zip("xyz", center, strict=True)),
                "size": (high - low).round(1).tolist(),
            }
    return result
