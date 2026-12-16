import sys
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_curve, roc_auc_score

DIR = Path(r"C:/Users/crono/Documents/Python/personal_projects/Projects/NaverReviewsProject/data/analysis/naver")
OUT = Path(r"C:/Users/crono/AppData/Local/Temp/claude/a338af2d39c6bbd5/04da4b2a-58b6-49c5-a1d6-54bfdf4d7081/scratchpad/roc_m1.png")

M1_COLS = ["waited", "is_tourist", "sentiment", "comp_alone",
           "ln_user_reviews", "ln_user_followers"]


def design(data, cols, const=True):
    places = pd.get_dummies(data["place"], prefix="place", drop_first=True, dtype=float)
    X = pd.concat([data[cols].astype(float), places], axis=1)
    return sm.add_constant(X) if const else X


def varying_places(data, y):
    keep = data.groupby("place")[y].transform(lambda s: s.nunique() > 1)
    return data[keep].reset_index(drop=True)


df = pd.read_csv(DIR / "naver_dataset.csv", encoding="utf-8-sig")
df_text = df[df["has_text"] == 1].reset_index(drop=True).copy()
df_text["is_tourist"] = df_text["purp_travel"].astype(float)
d1 = varying_places(df_text, "revisit")

X1 = design(d1, M1_COLS)
y1 = d1["revisit"].to_numpy()
groups = d1["user_id"]

folds = GroupKFold(n_splits=5)
oof_true, oof_score = [], []
fold_curves = []

from sklearn.linear_model import LogisticRegression
for k, (tr, te) in enumerate(folds.split(X1, y1, groups=groups), 1):
    try:
        res = sm.Logit(y1[tr], X1.iloc[tr]).fit(disp=False, maxiter=300)
        p_te = np.asarray(res.predict(X1.iloc[te]))
    except np.linalg.LinAlgError:
        mdl = LogisticRegression(C=1e3, max_iter=5000).fit(
            X1.iloc[tr].drop(columns="const"), y1[tr])
        p_te = mdl.predict_proba(X1.iloc[te].drop(columns="const"))[:, 1]
    auc = roc_auc_score(y1[te], p_te)
    fpr, tpr, _ = roc_curve(y1[te], p_te)
    fold_curves.append((fpr, tpr, auc, k))
    oof_true.append(y1[te])
    oof_score.append(p_te)

oof_true = np.concatenate(oof_true)
oof_score = np.concatenate(oof_score)
pooled_fpr, pooled_tpr, _ = roc_curve(oof_true, oof_score)
pooled_auc = roc_auc_score(oof_true, oof_score)
mean_auc = np.mean([c[2] for c in fold_curves])

print(f"N = {len(y1)}  |  pooled OOF AUC = {pooled_auc:.3f}  |  mean fold AUC = {mean_auc:.3f}")
for fpr, tpr, auc, k in fold_curves:
    print(f"  fold {k}: AUC = {auc:.3f}")

plt.figure(figsize=(6.2, 6))
for fpr, tpr, auc, k in fold_curves:
    plt.plot(fpr, tpr, lw=1.1, alpha=0.45, label=f"Fold {k} (AUC {auc:.2f})")
plt.plot(pooled_fpr, pooled_tpr, lw=2.6, color="#1a4fa0",
         label=f"Pooled OOF (AUC {pooled_auc:.3f})")
plt.plot([0, 1], [0, 1], "--", lw=1, color="gray", label="Chance (AUC 0.50)")

plt.xlabel("False positive rate (1 - specificity)")
plt.ylabel("True positive rate (sensitivity)")
plt.title("Model 1 (Revisit) — ROC, 5-fold CV grouped by reviewer")
plt.xlim(-0.01, 1.01)
plt.ylim(-0.01, 1.01)
plt.gca().set_aspect("equal")
plt.legend(loc="lower right", fontsize=8, framealpha=0.9)
plt.tight_layout()
plt.savefig(OUT, dpi=150)
print(f"\nSaved: {OUT}")
