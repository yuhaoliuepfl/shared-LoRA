"""Toy 7x7 heat maps of panel (c) of Figure 1 (illustration, not data).
Shared-initialization updates are drawn with pairwise correlation 0.58 (the measured cosine of Section 5),
independent ones uncorrelated; the mask marks positions where all three signs agree (the agreement test of
Section 5). Seed 41 is the first seed whose toy fractions equal the measured 25% / 53% as closely as 49 cells
allow (12/49 and 26/49)."""
import numpy as np
n = 7
rng = np.random.default_rng(41)
base = rng.normal(0, 1, (n, n))
shared = [np.clip(0.55 * (np.sqrt(0.58) * base + np.sqrt(0.42) * rng.normal(0, 1, (n, n))), -1, 1) for _ in range(3)]
indep = [np.clip(0.55 * rng.normal(0, 1, (n, n)), -1, 1) for _ in range(3)]


def col(v):
    v = float(np.clip(v, -1, 1))
    return f"adpos!{int(round(100 * v))}!white" if v >= 0 else f"adneg!{int(round(-100 * v))}!white"


def grid(M, x0, y0, s, mask=None):
    out = []
    for i in range(n):
        for j in range(n):
            c = ("keep" if mask[i, j] else "white") if mask is not None else col(M[i, j])
            out.append(f"\\fill[{c}] ({x0 + j * s:.3f},{y0 - (i + 1) * s:.3f}) rectangle ++({s:.3f},{s:.3f});")
    out.append(f"\\draw[gray!70,line width=0.3pt] ({x0:.3f},{y0:.3f}) rectangle ++({n * s:.3f},{-n * s:.3f});")
    return "\n".join(out)


agree = lambda Ms: np.all(np.stack(Ms) > 0, 0) | np.all(np.stack(Ms) < 0, 0)
ms, mi = agree(shared), agree(indep)
print("% shared agree", ms.mean(), "indep agree", mi.mean())
s = 0.16
code = []
for Ms, mask, y in ((indep, mi, 0.0), (shared, ms, -2.35)):
    for k, M in enumerate(Ms):
        code.append(grid(M, k * 1.32, y, s))
    code.append(grid(None, 4.55, y, s, mask))
open("heatmaps.tex", "w").write("\n".join(code))
