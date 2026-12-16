import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(r"C:/Users/crono/Documents/Python/personal_projects/Projects/NaverReviewsProject/data/analysis/naver")
OUT = r"C:/Users/crono/Documents/Python/personal_projects/Projects/topSongsProject/entrega2/figures/rating_dist.png"

df = pd.read_csv(DIR / "naver_dataset.csv", encoding="utf-8-sig")
# M2 sample: reviews with text and a star rating
d = df[(df["has_text"] == 1) & (df["rating"].notna())].copy()
print("M2 sample N =", len(d))

vc = d["rating"].value_counts().sort_index()
print("\n=== Full-scale rating distribution ===")
for r, n in vc.items():
    print(f"  {r:>3}  : {n:5d}  ({n/len(d)*100:5.1f}%)")

# 3-category grouping
low = (d["rating"] <= 3.5).sum()
mid = ((d["rating"] >= 4.0) & (d["rating"] <= 4.5)).sum()
top = (d["rating"] == 5.0).sum()
print("\n=== 3-category ===")
print(f"  LOW (<=3.5): {low} ({low/len(d)*100:.1f}%)")
print(f"  MID (4-4.5): {mid} ({mid/len(d)*100:.1f}%)")
print(f"  TOP (5.0)  : {top} ({top/len(d)*100:.1f}%)")

# ---- bar chart of full-scale distribution ----
ratings = vc.index.tolist()
counts = vc.values.tolist()
# color: 5.0 TOP dark, 4-4.5 mid, <=3.5 low
def col(r):
    if r == 5.0: return "#1a4fa0"
    if r >= 4.0: return "#6b9bd1"
    return "#c0392b"
colors = [col(r) for r in ratings]

fig, ax = plt.subplots(figsize=(5.6, 3.4))
bars = ax.bar([str(r) for r in ratings], counts, color=colors)
for b, n in zip(bars, counts):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+20, f"{n}\n{n/len(d)*100:.0f}%",
            ha="center", va="bottom", fontsize=8)
ax.set_xlabel("Star rating")
ax.set_ylabel("Number of reviews")
ax.set_title("Distribution of star ratings (M2 sample, N = %d)" % len(d))
ax.set_ylim(0, max(counts)*1.18)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig(OUT, dpi=150)
print("\nSaved:", OUT)
