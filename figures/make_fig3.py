"""Figure 3 without the loss-barrier panel. Values and error bars copied from the original fig3_shared.pdf."""
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
tasks = ["RESISC45", "EuroSAT", "MNIST", "SVHN"]
data = {
    "cos": {"ind": [(0.03, 0.02), (0.03, 0.01), (0.03, 0.01), (0.04, 0.02)],
            "sh":  [(0.98, 0.01), (0.97, 0.01), (0.95, 0.02), (0.94, 0.01)]},
    "sub": {"ind": [(0.43, 0.06), (0.50, 0.04), (0.54, 0.03), (0.55, 0.05)],
            "sh":  [(0.98, 0.01), (0.96, 0.01), (0.93, 0.03), (0.91, 0.02)]},
}
c_ind, c_sh = "#d4e3f3", "#9ccaa6"
e_ind, e_sh = "#1f4e79", "#1e5b33"
fig, axes = plt.subplots(1, 2, figsize=(390 / 72, 149 / 72))
x, w = np.arange(4), 0.38
for ax, key, title in zip(axes, ["cos", "sub"], [r"(a) similarity between $\Delta W$", "(b) subspace overlap"]):
    for vals, off, fc, ec in ((data[key]["ind"], -w / 2, c_ind, e_ind), (data[key]["sh"], w / 2, c_sh, e_sh)):
        m = np.array([v[0] for v in vals]); s = np.array([v[1] for v in vals])
        ax.bar(x + off, m, w, color=fc, zorder=2)
        ax.errorbar(x + off, m, yerr=s, fmt="none", ecolor=ec, elinewidth=1.0, capsize=3, zorder=3)
        for xi, mi, si in zip(x + off, m, s):
            ax.text(xi, (mi + si + 0.03) if mi < 0.2 else 0.015, f"{mi:.2f}$\\pm${si:.2f}", rotation=90, ha="center", va="bottom",
                    color=ec, fontsize=5.8, zorder=4)
    ax.set_xticks(x); ax.set_xticklabels(tasks, rotation=25, ha="right")
    ax.set_ylim(0, 1.08); ax.set_title(title, loc="left")
    ax.set_yticks([0, 0.5, 1.0]); ax.set_yticklabels(["0.0", "0.5", "1.0"])
    ax.tick_params(axis="both", length=3)
axes[1].set_yticks([0, 0.12, 0.5, 1.0]); axes[1].set_yticklabels(["0.0", "0.12", "0.5", "1.0"])
axes[1].get_yticklabels()[1].set_color("#e07b24")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=c_ind, label="independent $A$"), Patch(color=c_sh, label="shared $A$")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.0)
fig.savefig("fig3_shared.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig3_shared.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
