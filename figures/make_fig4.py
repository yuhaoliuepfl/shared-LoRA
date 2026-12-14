"""Figure 3 of the paper (fig:crosstask): cosine similarity between the updates of adapters trained on two different tasks.
Values and error bars copied from the original fig4_crosstask.pdf; same style as make_fig3.py."""
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
pairs = ["SVHN /\nMNIST\n(both digits)", "RESISC45 /\nEuroSAT\n(both satellite)", "SVHN /\nEuroSAT\n(mixed)",
         "MNIST /\nRESISC45\n(mixed)", "MNIST /\nEuroSAT\n(mixed)", "SVHN /\nRESISC45\n(mixed)"]
ind = [(0.0042, 0.0007), (0.0020, 0.0006), (0.0003, 0.0004), (0.0003, 0.0004), (0.0002, 0.0004), (0.0002, 0.0002)]
sh = [(0.1130, 0.0014), (0.0546, 0.0009), (0.0132, 0.0010), (0.0092, 0.0008), (0.0082, 0.0009), (0.0072, 0.0005)]
c_ind, c_sh = "#d4e3f3", "#9ccaa6"
e_ind, e_sh = "#1f4e79", "#1e5b33"

fig, ax = plt.subplots(figsize=(310 / 72, 112 / 72))
x, w = np.arange(len(pairs)), 0.38
for vals, off, fc, ec in ((ind, -w / 2, c_ind, e_ind), (sh, w / 2, c_sh, e_sh)):
    m = np.array([v[0] for v in vals]); s = np.array([v[1] for v in vals])
    ax.bar(x + off, m, w, color=fc, edgecolor=ec, linewidth=0.5, zorder=2)
    ax.errorbar(x + off, m, yerr=s, fmt="none", ecolor=ec, elinewidth=0.8, capsize=2, zorder=3)
    for xi, mi, si in zip(x + off, m, s):
        ax.text(xi, mi + si + 0.003, f"{mi:.4f}", ha="center", va="bottom", color=ec, fontsize=5.2, zorder=4)
ax.set_xticks(x); ax.set_xticklabels(pairs, fontsize=6.3, linespacing=1.1)
ax.set_ylim(0, 0.13); ax.set_yticks([0, 0.05, 0.10]); ax.set_yticklabels(["0.00", "0.05", "0.10"])
ax.set_ylabel(r"similarity between $\Delta W$")
ax.tick_params(axis="both", length=3)
ax.legend(handles=[Patch(facecolor=c_ind, edgecolor=e_ind, linewidth=0.5, label="independent $A$"),
                   Patch(facecolor=c_sh, edgecolor=e_sh, linewidth=0.5, label="shared $A$")],
          loc="upper right", frameon=False, fontsize=6.5)
fig.tight_layout()
fig.savefig("fig4_crosstask.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig4_crosstask.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
