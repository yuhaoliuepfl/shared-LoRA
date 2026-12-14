"""Figures of Section 5 (Experiment 10d): concept accuracy against the fraction of positions kept, and generated samples.
Usage: python make_fig_extraction.py ../results/exp10-sd/output"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from PIL import Image

R = sys.argv[1]
S = {**json.load(open(f"{R}/10d-color/summary_color.json")), **json.load(open(f"{R}/10d-shape/summary_shape.json"))}
CONCEPTS = [("red", "Red"), ("cube", "Cube"), ("sphere", "Sphere")]
GREEN, BLUE = "#2e7d4f", "#1f4e79"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

# ---------------- curves: concept accuracy vs fraction of positions actually kept
fig, axes = plt.subplots(1, 3, figsize=(397 / 72, 128 / 72), sharey=True)
for ax, (c, title) in zip(axes, CONCEPTS):
    o = S[c]
    for arm, col, mk, lab in (("s", GREEN, "s", "shared $A$"), ("i", BLUE, "o", "independent $A$")):
        pts = sorted({(v["kept_frac"], v["acc"]) for v in o["curves"][arm].values()})
        x = [100 * k for k, _ in pts]; y = [100 * a for _, a in pts]
        ax.plot(x, y, color=col, marker=mk, ms=3, lw=1.2, label=lab)
        ax.axhline(100 * o["base"][arm], color=col, lw=0.8, ls=(0, (3, 2)), alpha=0.8)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 25, 50, 100]); ax.set_xticklabels(["1", "2", "5", "10", "25", "50", "100"])
    ax.set_xlim(0.8, 125); ax.set_ylim(-3, 103)
    ax.set_title(title, loc="left")
    ax.set_xlabel("positions kept (%)")
axes[0].set_ylabel("concept accuracy (%)")
axes[0].legend(fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.55))
fig.tight_layout(w_pad=1.0)
fig.savefig("fig8_extraction_curves.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig8_extraction_curves.png", dpi=200, bbox_inches="tight", pad_inches=0.02)

# ---------------- samples: first four generation seeds (no selection), one row per model
ROWS = [("s", "single", "Shared $A$:\nsingle adapter"),
        ("s", "f0.50", "Shared $A$:\nagreeing positions"),
        ("i", "single", "Independent $A$:\nsingle adapter"),
        ("i", "f0.50", "Independent $A$:\nagreeing positions")]
N = 4
fig, axes = plt.subplots(len(ROWS), 3, figsize=(397 / 72, 4 * 397 / 72 / (3 * N) * 1.03 + 0.25),
                         gridspec_kw={"wspace": 0.04, "hspace": 0.06})
for j, (c, title) in enumerate(CONCEPTS):
    sub = "10d-color/exp10d_color" if c == "red" else "10d-shape/exp10d_shape"
    for i, (arm, kind, lab) in enumerate(ROWS):
        name = f"{c}_{arm}_b0_single" if kind == "single" else f"{c}_{arm}_{kind}"
        strip = Image.open(f"{R}/{sub}/grids/{name}.png").convert("RGB")
        h = strip.height
        img = np.asarray(strip.crop((0, 0, N * h, h)))
        res = json.load(open(f"{R}/{sub}/results/{name}.json"))
        ax = axes[i, j]
        ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        txt = f"{100 * res['concept_accuracy']:.1f}%"
        if kind != "single":
            txt += f"  ({100 * res['stats']['kept_frac']:.0f}% of positions)"
        ax.text(3, 6, txt, color="white", fontsize=6, va="top", ha="left",
                bbox=dict(facecolor="black", alpha=0.55, pad=1.2, lw=0))
        if j == 0:
            ax.set_ylabel(lab, fontsize=6.8, rotation=0, ha="right", va="center", labelpad=4)
        if i == 0:
            ax.set_title(title, fontsize=9)
fig.savefig("fig9_extraction_samples.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig9_extraction_samples.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
print("ok")
