"""Match text to visible LIBERO objects and parts using names, aliases and spatial relations."""

import math
import re

import numpy as np

SKIP = set("a an the and of with small large big object objects in image camera view item thing".split())
MOD = set(
    "left leftmost right rightmost center middle central front rear back near top bottom upper lower highest lowest side plain wooden wood metal plastic dark light bright flat grey gray black white red green yellow blue orange brown pink purple silver".split()
)
PLURAL = {"boxes": "box", "dishes": "dish", "glasses": "glass", "knives": "knife"}


def words(text):
    tokens = re.findall("[a-z]+", text.lower().replace("centre", "center"))
    return {
        PLURAL.get(t, t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us")) else t)
        for t in tokens
        if t not in SKIP
    }


REL = re.compile(
    r"\b(on top of|on|atop|above|below|under|inside|in front of|in|behind|beside|near|next to|between|(?:to the )?left of|(?:to the )?right of|with)\b",
    re.I,
)


def resolve(text, items, score, xy, *, center_distance=None):
    """items maps key to area. xy() uses visible image coordinates (column, row)."""
    text = text.lower().strip()

    def ranked(phrase):
        q = words(phrase)
        hits = [(s, items[k], k) for k in items if (s := score(q, k)) is not None]
        if not hits:
            return []
        best = max(s for s, n, k in hits)
        return [k for s, n, k in sorted(hits, reverse=True) if s == best]

    ref = []
    rel = ""
    head = text
    for m in REL.finditer(text):
        prefix = text[: m.start()]
        if not words(prefix) - MOD:
            continue
        suffix = text[m.end() :]
        head = prefix
        rel = m[0].lower()
        if not words(suffix) - MOD - {"side", "far", "hand", "most", "of", "screen", "picture", "very"}:
            head = text
        else:
            targets = re.split(r"\band\b", suffix, maxsplit=1) if rel == "between" else [suffix]
            ref = [picks[0] for part in targets if (picks := ranked(part))]
        break
    choices = ranked(head)
    q = words(head)
    if len(choices) < 2:
        return choices
    if q & {"left", "leftmost", "right", "rightmost"}:
        return sorted(choices, key=lambda k: xy(k)[0], reverse=bool(q & {"right", "rightmost"}))
    if ref:
        centers = [xy(r) for r in ref]
        tx, ty = [sum(c) / len(c) for c in zip(*centers, strict=True)]

        def distance(k):
            x, y = xy(k)
            wrong = (
                rel.endswith("left of")
                and x >= tx
                or rel.endswith("right of")
                and x <= tx
                or rel in ("on top of", "atop", "above", "on")
                and y >= ty
                or rel in ("under", "below")
                and y <= ty
            )
            return k in ref, wrong, math.hypot(x - tx, y - ty)

        return sorted(choices, key=distance)
    if center_distance is not None and words(text) & {"middle", "center", "central"}:
        # "in the center of the table" can be parsed as a relation with
        # no visible reference. Never override a resolved reference above.
        distances = {k: center_distance(k) for k in choices}
        if all(math.isfinite(d) for d in distances.values()):
            return sorted(choices, key=distances.get)
    if q & {"middle", "center", "central"}:
        xs = [xy(k)[0] for k in choices]
        return sorted(choices, key=lambda k: abs(xy(k)[0] - (min(xs) + max(xs)) / 2))
    if q & {"top", "bottom", "front", "back", "upper", "lower"}:
        return sorted(choices, key=lambda k: xy(k)[1], reverse=bool(q & {"bottom", "front", "lower"}))
    return choices


ALIASES = {
    "alphabet_soup": "can tin soup",
    "akita_black_bowl": "bowl dish",
    "bbq_sauce": "barbecue barbeque bottle",
    "butter": "box stick",
    "chocolate_pudding": "box",
    "cookies": "cookie box",
    "cream_cheese": "box package",
    "flat_stove": "stovetop cooktop burner",
    "glazed_rim_porcelain_ramekin": "white bowl dish cup",
    "ketchup": "bottle",
    "milk": "carton box",
    "moka_pot": "coffee maker",
    "orange_juice": "carton box",
    "plate": "white dish",
    "porcelain_mug": "white cup",
    "red_coffee_mug": "cup",
    "salad_dressing": "bottle",
    "tomato_sauce": "can tin",
    "white_yellow_mug": "cup",
    "wine_rack": "holder",
    "wooden_cabinet": "wood brown chest drawers",
    "white_cabinet": "chest drawers",
    "basket": "container bin",
}


def candidates(scene, ids):
    m = scene.model
    groups = {}
    for gid in ids:
        if gid < 0:
            continue
        body = m.body(int(m.geom_bodyid[gid])).name
        match = re.match(r"(.+?)_(\d+)_(.+)", body)
        if not match or body.startswith(("robot", "gripper", "mount")):
            continue
        base, number, suffix = match.groups()
        key = base + "_" + number
        groups.setdefault(key, []).append(gid)
        if suffix in ("cabinet_top", "cabinet_middle", "cabinet_bottom", "button", "door"):
            part = key + "_" + suffix
            groups.setdefault(part, []).append(gid)
            mesh = int(m.geom_dataid[gid])
            if mesh >= 0 and int(m.geom_type[gid]) == int(scene.mujoco.mjtGeom.mjGEOM_MESH):
                if "handle" in m.mesh(mesh).name:
                    groups.setdefault(part + "_handle", []).append(gid)
    return groups


def choose(query, regions, counts, geom, *, center_distance=None):
    def score(q, name):
        base, part = re.split(r"_\d+", name, maxsplit=1)
        actual = words(base)
        props = actual | words(ALIASES.get(base, ""))
        terms = words(part.replace("cabinet", ""))
        if "_cabinet_" in part:
            terms.add("drawer")
        if "button" in part:
            terms.update(["switch", "knob", "dial"])
        if "handle" in part and not q & {"handle", "pull", "grip"}:
            return None
        if "handle" in part:
            terms.update(["pull", "grip"])
        if part and not terms & q:
            return None
        common = (terms | props) & q
        if not common - set("white black red yellow brown wooden wood flat top bottom middle left right".split()):
            return None
        plain = int(base == "porcelain_mug" and "white" in q and "yellow" not in q)
        return len(common), plain, len(q & (actual | terms))

    def xy(key):
        y, x = np.nonzero(np.isin(geom, regions[key]))
        return x.mean(), y.mean()

    return resolve(
        query, {k: sum(counts[i] for i in g) for k, g in regions.items()}, score, xy, center_distance=center_distance
    )


def match_geoms(scene, view, geom, query, *, world_map):
    """Return the visible geometry IDs of the best match, or an empty list."""
    if "regions" not in view:
        ids, counts = np.unique(geom, return_counts=True)
        view["regions"] = candidates(scene, ids), dict(zip(ids, counts, strict=True))
    regions, counts = view["regions"]
    points = None

    def tabletop_distance(key):
        # Backproject depth only for ambiguous queries about the center of the table.
        nonlocal points
        try:
            table = scene.model.body("table").id
        except KeyError:
            return float("inf")
        if points is None:
            points = world_map(view)
        xy = points[np.isin(geom, regions[key]), :2]
        xy = xy[np.isfinite(xy).all(axis=1)]
        if not len(xy):
            return float("inf")
        center = scene.frame.point(scene.data.xpos[table])[:2]
        return float(np.linalg.norm(np.median(xy, axis=0) - center))

    options = choose(query, regions, counts, geom, center_distance=tabletop_distance)
    return regions[options[0]] if options else []
