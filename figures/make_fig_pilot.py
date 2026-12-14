"""Figure of the pilot run (Appendix, fig:pilot): concept accuracy against training steps.
Usage: python make_fig_pilot.py ../results/exp10-sd/output"""
import json, sys
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

P = json.load(open(f"{sys.argv[1]}/10b/pilot/pilot.json"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.4, 1.6))
for c, col, mk, lab in (("red", "#c0392b", "o", "red (color)"), ("cube", "#4d4d4d", "s", "cube (shape)")):
    xs = sorted(P["concept_accuracy"][c], key=int)
    ax.plot([int(s) for s in xs], [100 * P["concept_accuracy"][c][s] for s in xs],
            color=col, marker=mk, ms=3, lw=1.2, label=lab)
ax.axhline(90, color="0.4", lw=0.8, ls=":")
ax.axvline(P["chosen_steps"], color="0.5", lw=0.8, ls="--")
ax.text(P["chosen_steps"] - 20, 4, f"chosen: {P['chosen_steps']}", color="0.4", fontsize=6.5, ha="right", va="bottom")
ax.set_xlim(-50, 1550); ax.set_ylim(-3, 103)
ax.set_xticks(range(0, 1501, 250)); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel("training step"); ax.set_ylabel("concept accuracy (%)")
ax.legend(fontsize=6.5, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.08))
fig.tight_layout()
fig.savefig("fig10_pilot.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig("fig10_pilot.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
