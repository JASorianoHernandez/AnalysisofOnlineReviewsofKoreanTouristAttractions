import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = r"C:/Users/crono/Documents/Python/personal_projects/Projects/topSongsProject/esqueleto2/english/figures/forest_m2_stacked.png"

# order top->bottom as in original: autumn, photos, followers, waited, sentiment
labels = ["Season: autumn", "ln(1+photos)", "ln(1+followers)", "Waited", "Sentiment"]

# (OR, ci_low, ci_high, significant)
mid = {
    "Sentiment":        (0.44, 0.33, 0.59, True),
    "Waited":           (1.21, 0.83, 1.77, False),
    "ln(1+followers)":  (0.95, 0.87, 1.04, False),
    "ln(1+photos)":     (0.81, 0.59, 1.12, False),
    "Season: autumn":   (0.39, 0.29, 0.53, True),
}
low = {
    "Sentiment":        (0.04, 0.03, 0.06, True),
    "Waited":           (3.10, 1.77, 5.43, True),
    "ln(1+followers)":  (0.71, 0.60, 0.84, True),
    "ln(1+photos)":     (0.44, 0.20, 0.97, True),
    "Season: autumn":   (0.38, 0.22, 0.66, True),
}

BLUE = "#1a4fa0"
GRAY = "#9aa0a6"

fig, axes = plt.subplots(2, 1, figsize=(4.3, 5.4), sharex=False)

for ax, data, title in [(axes[0], mid, "Model 2: MID vs TOP"),
                        (axes[1], low, "Model 2: LOW vs TOP")]:
    ys = np.arange(len(labels))[::-1]  # so first label is on top
    for y, lab in zip(ys, labels):
        orr, lo, hi, sig = data[lab]
        c = BLUE if sig else GRAY
        ax.plot([lo, hi], [y, y], "-", color=c, lw=1.8, zorder=2)
        ax.plot(orr, y, "o", color=c, ms=6, zorder=3)
    ax.axvline(1.0, ls="--", color="gray", lw=1, zorder=1)
    ax.set_xscale("log")
    ax.set_yticks(np.arange(len(labels))[::-1])
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Odds ratio (log scale; vs TOP)", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print(f"Saved: {OUT}")
