import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = r"C:/Users/crono/Documents/Python/personal_projects/Projects/topSongsProject/esqueleto3/figures/forest_m2_stacked.png"

labels = ["Season: autumn", "ln(1+photos)", "ln(1+followers)", "Waited", "Sentiment"]
# (B, SE, significant p<.05)
mid = {  # MID vs LOW
    "Sentiment":       (2.3183, 0.1542, True),
    "Waited":          (-0.9389, 0.2267, True),
    "ln(1+followers)": (0.2990, 0.0710, True),
    "ln(1+photos)":    (0.6148, 0.3302, False),
    "Season: autumn":  (0.0266, 0.2318, False),
}
top = {  # TOP vs LOW
    "Sentiment":       (3.1419, 0.1489, True),
    "Waited":          (-1.1296, 0.2094, True),
    "ln(1+followers)": (0.3477, 0.0691, True),
    "ln(1+photos)":    (0.8263, 0.3199, True),
    "Season: autumn":  (0.9699, 0.2169, True),
}
BLUE, GRAY = "#1a4fa0", "#9aa0a6"

fig, axes = plt.subplots(2, 1, figsize=(4.3, 5.4))
for ax, data, title in [(axes[0], mid, "Model 2: MID vs LOW"),
                        (axes[1], top, "Model 2: TOP vs LOW")]:
    ys = np.arange(len(labels))[::-1]
    for y, lab in zip(ys, labels):
        b, se, sig = data[lab]
        orr = np.exp(b); lo = np.exp(b-1.96*se); hi = np.exp(b+1.96*se)
        c = BLUE if sig else GRAY
        ax.plot([lo, hi], [y, y], "-", color=c, lw=1.8, zorder=2)
        ax.plot(orr, y, "o", color=c, ms=6, zorder=3)
    ax.axvline(1.0, ls="--", color="gray", lw=1, zorder=1)
    ax.set_xscale("log")
    ax.set_yticks(np.arange(len(labels))[::-1]); ax.set_yticklabels(labels, fontsize=9)
    ax.set_ylim(-0.6, len(labels)-0.4)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Odds ratio (log scale; vs LOW)", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
print("Saved:", OUT)
