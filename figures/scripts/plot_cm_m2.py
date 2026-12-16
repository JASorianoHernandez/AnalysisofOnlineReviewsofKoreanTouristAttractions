import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = r"C:/Users/crono/AppData/Local/Temp/claude/a338af2d39c6bbd5/04da4b2a-58b6-49c5-a1d6-54bfdf4d7081/scratchpad/cm_m2.png"

labels = ["TOP", "MID", "LOW"]
# rows = actual, cols = predicted  (order TOP, MID, LOW)
cm = np.array([[2982, 10,  48],
               [684,   9,  35],
               [138,   1, 137]], dtype=float)

row_tot = cm.sum(axis=1, keepdims=True)
rec = cm / row_tot  # row-normalized (recall per actual class)

fig, ax = plt.subplots(figsize=(5.4, 4.8))
im = ax.imshow(rec, cmap="Blues", vmin=0, vmax=1)

ax.set_xticks(range(3)); ax.set_xticklabels([f"Pred\n{l}" for l in labels])
ax.set_yticks(range(3)); ax.set_yticklabels([f"Actual {l}" for l in labels])
ax.set_xlabel("Predicted class")
ax.set_ylabel("Actual class")
ax.set_title("Model 2 (Rating) \u2014 Confusion matrix\n(color = row share / recall; n per cell)")

for i in range(3):
    for j in range(3):
        n = int(cm[i, j]); p = rec[i, j]
        color = "white" if p > 0.55 else "#15325b"
        ax.text(j, i, f"{n}\n{p*100:.0f}%", ha="center", va="center",
                color=color, fontsize=11,
                fontweight="bold" if i == j else "normal")

# recall annotations on the right
for i in range(3):
    ax.text(3.05, i, f"recall={rec[i,i]*100:.0f}%", va="center", ha="left",
            fontsize=8, color="#444")

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.16)
cbar.set_label("Row share (recall)")
ax.set_xlim(-0.5, 2.5)
plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")

# print quick stats
for i, l in enumerate(labels):
    print(f"{l}: recall = {rec[i,i]*100:.1f}%  (n={int(row_tot[i,0])})")
exact = np.trace(cm) / cm.sum()
print(f"Exact accuracy = {exact*100:.1f}%  | baseline (always TOP) = {row_tot[0,0]/cm.sum()*100:.1f}%")
print(f"Saved: {OUT}")
