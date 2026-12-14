"""Figure 5: merging the factors of adapters trained on disjoint shards of RESISC45.
Data: kaggle/exp8-shards-allS (the 16 shard adapters of exp1-shards; its S = 2, 4, 8 rows reproduce exp1 exactly).
Points: mean over subsets of S shard adapters (S = 2..7: five subsets; S = 8: all shards);
error bars: standard deviation over subsets.
Usage: python make_fig5.py ../results"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = json.load(open(f"{sys.argv[1]}/exp8-shards-allS/output/analysis_shards_allS/shards.json"))["test"]
rows = D["rows"]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
BLUE, GREEN, GRAY = "#1f4e79", "#2e7d4f", "#7f7f7f"
SS = list(range(2, 9))

def stat(cond, f):
    m = [np.mean([f(r) for r in rows if r["cond"] == cond and r["S"] == S]) for S in SS]
    s = [np.std([f(r) for r in rows if r["cond"] == cond and r["S"] == S]) for S in SS]
    return np.array(m), np.array(s)

fig, ax = plt.subplots(1, 2, figsize=(390 / 72, 140 / 72))
kw = dict(ms=4, lw=1.3, capsize=2.5)

# (a) energy beyond rank r of the dense average
for cond, c, mk, lab, dy in (("independent", BLUE, "o", "independent $A$", 0), ("shared", GREEN, "s", "shared $A$", 0)):
    m, s = stat(cond, lambda r: 100 * r["energy_beyond_r"])
    ax[0].errorbar(SS, m, yerr=s, color=c, marker=mk, **kw)
    ax[0].annotate(lab, (SS[-1], m[-1]), xytext=(-4, 6), textcoords="offset points", ha="right", color=c, fontsize=8)
ax[0].set_title("(a) energy beyond rank $r$ (%)", loc="left")
ax[0].set_ylim(-2, 40)

# (b) accuracy of the merged adapter
lines = (("shared", "factor", GREEN, "-", "s", r"shared $A$: $\bar B\bar A$ (rank $r$)"),
         ("independent", "dense", BLUE, "--", "o", r"independent $A$: dense average (rank $Sr$)"),
         ("independent", "svd", BLUE, ":", "o", r"independent $A$: truncated SVD (rank $r$)"))
for cond, op, c, ls, mk, lab in lines:
    m, s = stat(cond, lambda r: 100 * r[op]["acc"])
    ax[1].errorbar(SS, m, yerr=s, color=c, ls=ls, marker=mk, **kw)
single = 100 * np.mean([v["acc"] for k, v in D["single"].items() if k.startswith("a0_")])  # the 8 shared-A shard adapters
ax[1].axhline(single, color=GRAY, lw=1, ls="-.")
ax[1].set_title("(b) accuracy (%)", loc="left")
ax[1].set_ylim(86.8, 89.6); ax[1].set_yticks([87, 88, 89])

for a in ax:
    a.set_xticks(SS); a.set_xlabel("adapters merged")
handles = [Line2D([], [], color=c, ls=ls, marker=mk, ms=4, lw=1.3, label=lab) for _, _, c, ls, mk, lab in lines]
handles.append(Line2D([], [], color=GRAY, ls="-.", lw=1, label=r"single shard adapter (shared $A$)"))
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02),
           columnspacing=1.5, handlelength=2.4)
fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=2.5)
fig.savefig("fig5_factor_merge.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig5_factor_merge.png", dpi=200, bbox_inches="tight", pad_inches=0.02)

for cond in ("shared", "independent"):
    e, _ = stat(cond, lambda r: 100 * r["energy_beyond_r"])
    print(cond, "energy%", np.round(e, 2).tolist())
    for op in ("dense", "factor", "svd"):
        a, _ = stat(cond, lambda r: 100 * r[op]["acc"])
        print("  ", op, np.round(a, 2).tolist())
print("single (shared)", round(float(single), 2))
