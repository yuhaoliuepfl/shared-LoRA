"""Experiment 10 image manifest: every render, its attributes and its seed, fixed before any rendering.

Training sets: for each concept, three disjoint batches of 36 images. The concept attribute is fixed; the two other
attributes are fully balanced within every batch, so the concept is the only attribute shared by all 36 images.
    red    : color = red,    3 shapes x 2 materials x 6 images
    blue   : color = blue,   3 shapes x 2 materials x 6 images             (added for Experiment 10c/10d)
    cube   : shape = cube,   3 colors (red, green, purple) x 2 materials x 6 images
    sphere : shape = sphere, 3 colors (red, green, purple) x 2 materials x 6 images   (added for Experiment 10c/10d)
    metal  : material=metal, 3 colors (red, green, purple) x 3 shapes x 4 images  (rendered, not used: classifier gate)
The seeds of red, cube, metal and the validation set are those of Experiment 10a/10b and are unchanged.
Validation set (for the attribute classifier only, never for training): 8 colors x 3 shapes x 2 materials x 2 = 96.
Seeds are unique across the whole manifest.
"""
import itertools

CONCEPTS = {"red": ("color", "red"), "cube": ("shape", "cube"), "metal": ("material", "metal"),
            "blue": ("color", "blue"), "sphere": ("shape", "sphere")}   # order fixes the seed range of each concept
COLORS8 = ["red", "blue", "green", "yellow", "purple", "cyan", "brown", "gray"]
NUIS_COLORS = ["red", "green", "purple"]
SHAPES = ["cube", "sphere", "cylinder"]
MATERIALS = ["rubber", "metal"]
N_BATCHES = 3


def _batch_rows(concept, b):
    ci = list(CONCEPTS).index(concept)
    if concept in ("red", "blue"):
        combos, reps = [(concept, s, m) for s in SHAPES for m in MATERIALS], 6
    elif concept in ("cube", "sphere"):
        combos, reps = [(c, concept, m) for c in NUIS_COLORS for m in MATERIALS], 6
    else:
        combos, reps = [(c, s, "metal") for c in NUIS_COLORS for s in SHAPES], 4
    rows = []
    for k, (rep, (c, s, m)) in enumerate(itertools.product(range(reps), combos)):   # interleaved: all combos, then repeat
        seed = 100000 * (ci + 1) + 1000 * b + k
        rows.append({"split": f"{concept}_b{b}", "concept": concept, "batch": b, "color": c, "shape": s,
                     "material": m, "seed": seed, "file": f"{concept}_b{b}/{k:02d}_{c}_{s}_{m}.png"})
    return rows


def manifest():
    rows = [r for c in CONCEPTS for b in range(N_BATCHES) for r in _batch_rows(c, b)]
    for k, (rep, c, s, m) in enumerate(itertools.product(range(2), COLORS8, SHAPES, MATERIALS)):
        rows.append({"split": "val", "concept": None, "batch": None, "color": c, "shape": s, "material": m,
                     "seed": 900000 + k, "file": f"val/{k:03d}_{c}_{s}_{m}.png"})
    seeds = [r["seed"] for r in rows]
    assert len(seeds) == len(set(seeds)), "seeds not unique"
    return rows


if __name__ == "__main__":
    import collections
    rows = manifest()
    print(len(rows), "renders")
    print(collections.Counter(r["split"] for r in rows))
