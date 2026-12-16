# -*- coding: utf-8 -*-
"""
Reference pipeline: UCI Pima Indians Diabetes + Metaheuristic-Optimized ML
==========================================================================
Stages:
  1) Load dataset (UCI Pima via mirror; saved locally for reproducibility)
  2) EDA summary
  3) Leakage-free preprocessing (imputation + scaling inside CV folds)
  4) Baseline ML models (5-fold stratified CV + hold-out test)
  5) Metaheuristic optimization:
       a) Binary GWO  -> feature selection (wrapper: KNN, CV-F1 fitness)
       b) Binary PSO  -> feature selection (same protocol)
       c) PSO         -> SVM hyperparameter tuning (C, gamma)
       d) Hybrid PSO  -> feature mask + SVM hyperparams simultaneously
  6) Final comparison on hold-out test set + statistical tests
  7) Charts (convergence, comparison, ROC, FS frequency, confusion matrix)
All figures use English labels because the target paper is international.
"""
import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, matthews_corrcoef, confusion_matrix,
                             roc_curve)

warnings.filterwarnings("ignore")
RS = 42
rng = np.random.default_rng(RS)

OUT  = "/home/z/my-project/download"
DATA = f"{OUT}/data"; RES = f"{OUT}/results"; CODE = f"{OUT}/code"
for d in (DATA, RES, CODE):
    os.makedirs(d, exist_ok=True)

RAW = f"{DATA}/pima_raw.csv"
URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/pima-indians-diabetes/pima-indians-diabetes.data",
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
]
COLS = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI",
        "DiabetesPedigreeFunction","Age","Outcome"]
FEATS = COLS[:-1]
D = len(FEATS)

# ------------------------------------------------------------------ 1) data
def load_data():
    if os.path.exists(RAW):
        return pd.read_csv(RAW)
    for url in URLS:
        try:
            df = pd.read_csv(url, header=None, names=COLS)
            if df.shape == (768, 9):
                df.to_csv(RAW, index=False)
                print(f"dataset saved -> {RAW}  (source: {url})")
                return df
        except Exception as e:
            print("download failed:", url, e)
    raise RuntimeError("Could not download dataset.")

t0 = time.time()
df = load_data()
print("shape:", df.shape, "| class counts:", df["Outcome"].value_counts().to_dict())

# ------------------------------------------------------------------ 2) EDA
zero_invalid = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
zero_counts = {c: int((df[c] == 0).sum()) for c in zero_invalid}
with open(f"{RES}/eda_summary.txt", "w") as f:
    f.write("UCI Pima Indians Diabetes - EDA summary\n" + "="*60 + "\n")
    f.write(f"Instances: {df.shape[0]} | Features: {D} | Class balance: "
            f"{df['Outcome'].value_counts().to_dict()}\n\n")
    f.write("Physiologically impossible zeros treated as missing:\n")
    for k, v in zero_counts.items():
        f.write(f"  {k:22s}: {v:3d} zeros ({100*v/df.shape[0]:.1f}%)\n")
    f.write("\n" + df.describe().T.to_string() + "\n\n")
    f.write("Correlation with Outcome:\n")
    f.write(df[COLS].corr()["Outcome"].drop("Outcome").sort_values(ascending=False).to_string() + "\n")

# NaN-form so that imputation happens INSIDE the folds (no leakage)
df2 = df.copy()
df2[zero_invalid] = df2[zero_invalid].replace(0, np.nan)
X, y = df2[FEATS], df2["Outcome"].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20,
                                          stratify=y, random_state=RS)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)

def pipe(clf):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc",  StandardScaler()),
                     ("clf", clf)])

def cv_eval(clf, Xx, yy):
    r = cross_validate(clf, Xx, yy, cv=cv,
                       scoring=("accuracy", "f1", "roc_auc"), n_jobs=1)
    return r["test_accuracy"], r["test_f1"], r["test_roc_auc"]

def test_eval(clf, Xx_tr, yy_tr, Xx_te, yy_te):
    clf.fit(Xx_tr, yy_tr)
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(Xx_te)[:, 1]
    else:
        p = clf.decision_function(Xx_te)
    yh = clf.predict(Xx_te)
    return dict(Accuracy=accuracy_score(yy_te, yh),
                Precision=precision_score(yy_te, yh, zero_division=0),
                Recall=recall_score(yy_te, yh, zero_division=0),
                F1=f1_score(yy_te, yh, zero_division=0),
                AUC=roc_auc_score(yy_te, p),
                MCC=matthews_corrcoef(yy_te, yh))

# ------------------------------------------------------- 4) baseline models
print("\n--- Stage 4: baselines (5-fold CV on train, then hold-out test) ---")
baselines = {
    "Logistic Regression": pipe(LogisticRegression(max_iter=1000)),
    "KNN (k=5)":           pipe(KNeighborsClassifier(5)),
    "SVM (RBF default)":   pipe(SVC(probability=True, random_state=RS)),
    "Decision Tree":       pipe(DecisionTreeClassifier(random_state=RS)),
    "Random Forest":       pipe(RandomForestClassifier(200, random_state=RS)),
    "Naive Bayes":         pipe(GaussianNB()),
    "MLP":                 pipe(MLPClassifier((32, 16), max_iter=1000, random_state=RS)),
}
try:
    from xgboost import XGBClassifier
    baselines["XGBoost"] = pipe(XGBClassifier(n_estimators=200, max_depth=4,
                                              learning_rate=0.1, random_state=RS,
                                              eval_metric="logloss"))
except Exception as e:
    print("no xgboost:", e)

base_cv_rows, base_test_rows = [], []
for name, m in baselines.items():
    a, f1s, auc = cv_eval(m, X_tr, y_tr)
    te = test_eval(m, X_tr, y_tr, X_te, y_te)
    base_cv_rows.append(dict(Model=name, CV_Acc_mean=a.mean(), CV_Acc_std=a.std(),
                             CV_F1_mean=f1s.mean(), CV_F1_std=f1s.std(),
                             CV_AUC_mean=auc.mean(), CV_AUC_std=auc.std()))
    base_test_rows.append(dict(Model=name, n_features=D, **te))
    print(f"{name:22s} CV-F1={f1s.mean():.3f}+-{f1s.std():.3f}  AUC={auc.mean():.3f}"
          f" | Test-F1={te['F1']:.3f}  Acc={te['Accuracy']:.3f}")
pd.DataFrame(base_cv_rows).to_csv(f"{RES}/baseline_cv_results.csv", index=False)
pd.DataFrame(base_test_rows).to_csv(f"{RES}/baseline_test_results.csv", index=False)

# -------------------------------------------------- 5) metaheuristic engines
POP, IT, RUNS = 8, 25, 10
FS_PEN = 0.01   # fitness penalty per fraction of selected features

def fs_fitness(mask):
    if mask.sum() == 0:
        return 0.0
    cols = np.where(mask == 1)[0]
    _, f1s, _ = cv_eval(pipe(KNeighborsClassifier(5)), X_tr.iloc[:, cols], y_tr)
    return f1s.mean() - FS_PEN * len(cols) / D

def tune_fitness(logC, logG):
    _, f1s, auc = cv_eval(pipe(SVC(C=10**logC, gamma=10**logG)), X_tr, y_tr)
    return 0.5 * f1s.mean() + 0.5 * auc.mean()

def hyb_fitness(gene):
    mask = (gene[:D] > 0.5).astype(int)
    if mask.sum() == 0:
        return 0.0
    cols = np.where(mask == 1)[0]
    _, f1s, auc = cv_eval(pipe(SVC(C=10**gene[D], gamma=10**gene[D+1])),
                          X_tr.iloc[:, cols], y_tr)
    return f1s.mean() - FS_PEN * len(cols) / D

def binary_gwo(fitness, dim):
    """Standard GWO (Mirjalili 2014) + sigmoid transfer -> binary."""
    pos = rng.uniform(0, 1, (POP, dim))
    leaders = [None, None, None]          # (continuous anchor, fitness, mask)
    lf = [-np.inf, -np.inf, -np.inf]
    curve = []
    for it in range(IT):
        a = 2 - 2 * it / (IT - 1)
        masks = (1 / (1 + np.exp(-5 * (pos - 0.5))) > rng.random((POP, dim))).astype(int)
        fits = np.array([fitness(m) for m in masks])
        order = np.argsort(fits)[::-1][:3]
        for k, i in enumerate(order):
            if fits[i] > lf[k]:
                lf[k] = fits[i]
                leaders[k] = (pos[i].copy(), fits[i], masks[i].copy())
        al_c = leaders[0][0].astype(float)
        be_c, de_c = leaders[1][0], leaders[2][0]
        for i in range(POP):
            A1, C1 = 2*a*rng.random(dim) - a, 2*rng.random(dim)
            A2, C2 = 2*a*rng.random(dim) - a, 2*rng.random(dim)
            A3, C3 = 2*a*rng.random(dim) - a, 2*rng.random(dim)
            X1 = al_c - A1*np.abs(C1*al_c - pos[i])
            X2 = be_c - A2*np.abs(C2*be_c - pos[i])
            X3 = de_c - A3*np.abs(C3*de_c - pos[i])
            pos[i] = np.clip((X1 + X2 + X3) / 3, 0, 1)
        curve.append(lf[0])
    return lf[0], leaders[0][2], curve

def binary_pso(fitness, dim):
    """Classic binary PSO with sigmoid transfer function."""
    x  = (rng.random((POP, dim)) > 0.5).astype(int)
    v  = rng.normal(0, 0.5, (POP, dim))
    p  = x.copy()
    pf = np.array([fitness(m) for m in x])
    gi = int(np.argmax(pf)); g, gf = p[gi].copy(), pf[gi]
    curve = []
    for it in range(IT):
        w = 0.9 - 0.5 * it / (IT - 1)
        for i in range(POP):
            r1, r2 = rng.random(dim), rng.random(dim)
            v[i] = w*v[i] + 2*r1*(p[i]-x[i]) + 2*r2*(g-x[i])
            x[i] = (1/(1+np.exp(-v[i])) > rng.random(dim)).astype(int)
            f = fitness(x[i])
            if f > pf[i]:
                pf[i], p[i] = f, x[i].copy()
            if f > gf:
                gf, g = f, x[i].copy()
        curve.append(gf)
    return gf, g, curve

def pso_continuous(fitness, dim, lbv, ubv):
    x  = rng.uniform(lbv, ubv, (POP, dim))
    v  = rng.normal(0, 0.1, (POP, dim))
    p, pf = x.copy(), np.array([fitness(xx) for xx in x])
    gi = int(np.argmax(pf)); g, gf = p[gi].copy(), pf[gi]
    curve = []
    for it in range(IT):
        w = 0.9 - 0.5 * it / (IT - 1)
        for i in range(POP):
            r1, r2 = rng.random(dim), rng.random(dim)
            v[i] = w*v[i] + 2*r1*(p[i]-x[i]) + 2*r2*(g-x[i])
            x[i] = np.clip(x[i] + v[i], lbv, ubv)
            f = fitness(x[i])
            if f > pf[i]:
                pf[i], p[i] = f, x[i].copy()
            if f > gf:
                gf, g = f, x[i].copy()
        curve.append(gf)
    return gf, g, curve

TUNE_LB, TUNE_UB = np.array([-2.0, -4.0]), np.array([2.0, 1.0])
experiments = {
    "bGWO-FS":  ("fs",   lambda: binary_gwo(fs_fitness, D)),
    "bPSO-FS":  ("fs",   lambda: binary_pso(fs_fitness, D)),
    "PSO-SVM":  ("tune", lambda: pso_continuous(lambda g: tune_fitness(g[0], g[1]), 2, TUNE_LB, TUNE_UB)),
    "Hyb-PSO":  ("hyb",  lambda: pso_continuous(hyb_fitness, D+2,
                                                np.r_[np.zeros(D), TUNE_LB],
                                                np.r_[np.ones(D), TUNE_UB])),
}
log_curves, opt_runs, opt_best = {}, {}, {}
for name, (kind, fn) in experiments.items():
    print(f"\n--- Stage 5: optimizing with {name} ({RUNS} runs x POP{POP} x IT{IT}) ---")
    t1 = time.time()
    runs, curves, masks_seen = [], [], np.zeros(D)
    best = dict(f=-np.inf, sol=None)
    for r in range(RUNS):
        f, sol, c = fn()
        runs.append(f); curves.append(c)
        if kind == "fs":
            masks_seen += sol
            if f > best["f"]:
                best = dict(f=f, sol=sol.copy())
        else:
            if f > best["f"]:
                best = dict(f=f, sol=sol.copy())
        print(f"  run {r+1:2d}: best fitness = {f:.4f}")
    opt_runs[name] = np.array(runs)
    log_curves[name] = np.array(curves)
    opt_best[name] = dict(kind=kind, best=best, masks_freq=masks_seen / RUNS,
                          time_s=round(time.time() - t1, 1))
    print(f"  {name}: mean={np.mean(runs):.4f} +- {np.std(runs):.4f} "
          f"({opt_best[name]['time_s']}s)")
    pd.DataFrame(dict(run=range(1, RUNS+1), best_fitness=runs)).to_csv(
        f"{RES}/runs_{name}.csv", index=False)

# ------------------------------------------------------- 6) final optimized models
print("\n--- Stage 6: final models from optimization, hold-out test ---")
final_rows, roc_curves = [], {}
name_best_base = "SVM (RBF default)"
base_test_df = pd.DataFrame(base_test_rows)
svc_default_te = base_test_df.loc[base_test_df.Model == name_best_base].iloc[0]

# a) FS models: KNN on selected features
for name in ("bGWO-FS", "bPSO-FS"):
    mask = opt_best[name]["best"]["sol"].astype(int)
    cols = np.where(mask == 1)[0]
    m = pipe(KNeighborsClassifier(5))
    te = test_eval(m, X_tr.iloc[:, cols], y_tr, X_te.iloc[:, cols], y_te)
    final_rows.append(dict(Model=f"KNN-FS({name})", n_features=len(cols), **te))
    sel = [FEATS[i] for i in cols]
    print(f"{name}: selected {len(cols)} features -> {sel}")
    print(f"   test: {te}")

# b) tuned SVM
g = opt_best["PSO-SVM"]["best"]["sol"]
C, gamma = 10**g[0], 10**g[1]
m = pipe(SVC(C=C, gamma=gamma, probability=True, random_state=RS))
te = test_eval(m, X_tr, y_tr, X_te, y_te)
final_rows.append(dict(Model=f"SVM-PSO(C={C:.2f},g={gamma:.4f})", n_features=D, **te))
print(f"PSO-SVM: C={C:.3f}, gamma={gamma:.5f} -> test {te}")

# c) hybrid: mask + params
g = opt_best["Hyb-PSO"]["best"]["sol"]
mask = (g[:D] > 0.5).astype(int)
cols = np.where(mask == 1)[0]
C, gamma = 10**g[D], 10**g[D+1]
m = pipe(SVC(C=C, gamma=gamma, probability=True, random_state=RS))
hyb_te = test_eval(m, X_tr.iloc[:, cols], y_tr, X_te.iloc[:, cols], y_te)
final_rows.append(dict(Model=f"Hybrid-PSO({len(cols)}feat,C={C:.2f},g={gamma:.4f})",
                       n_features=len(cols), **hyb_te))
print(f"Hyb-PSO: features={[FEATS[i] for i in cols]}, C={C:.3f}, gamma={gamma:.5f}")
print(f"   test: {hyb_te}")

final_df = pd.concat([base_test_df, pd.DataFrame(final_rows)], ignore_index=True)
final_df.to_csv(f"{RES}/final_test_results.csv", index=False)
print("\nFinal test table:\n", final_df.round(3).to_string(index=False))

# feature-selection frequency
fs_freq = pd.DataFrame(dict(Feature=FEATS,
                            bGWO=opt_best["bGWO-FS"]["masks_freq"],
                            bPSO=opt_best["bPSO-FS"]["masks_freq"]))
fs_freq.to_csv(f"{RES}/feature_selection_frequency.csv", index=False)

# ------------------------------------------------------------ statistical tests
stats_lines = ["Statistical tests\n" + "="*60]
try:
    s, p = wilcoxon(opt_runs["bGWO-FS"], opt_runs["bPSO-FS"])
    stats_lines.append(f"Wilcoxon bGWO-FS vs bPSO-FS (10 paired runs, best CV fitness): "
                       f"W={s:.1f}, p={p:.4f}")
except Exception as e:
    stats_lines.append(f"Wilcoxon bGWO vs bPSO failed: {e}")
try:
    s, p = wilcoxon(opt_runs["Hyb-PSO"], opt_runs["PSO-SVM"])
    stats_lines.append(f"Wilcoxon Hyb-PSO vs PSO-SVM (10 paired runs): W={s:.1f}, p={p:.4f}")
except Exception as e:
    stats_lines.append(f"Wilcoxon Hyb vs Tune failed: {e}")
# paired 5-fold CV: default SVM vs final hybrid config on the same train folds
a1, f1s1, _ = cv_eval(pipe(SVC(probability=True, random_state=RS)), X_tr, y_tr)
a2, f1s2, _ = cv_eval(pipe(SVC(C=C, gamma=gamma)), X_tr.iloc[:, cols], y_tr)
try:
    s, p = wilcoxon(f1s2, f1s1)
    stats_lines.append(f"Wilcoxon 5-fold CV F1: Hybrid-PSO config vs default SVM: W={s:.1f}, p={p:.4f}")
except Exception as e:
    stats_lines.append(f"Paired CV Wilcoxon failed: {e}")
imp = 100 * (hyb_te['F1'] - svc_default_te['F1']) / svc_default_te['F1']
stats_lines.append(f"Hybrid-PSO vs default SVM: test F1 {hyb_te['F1']:.3f} vs "
                   f"{svc_default_te['F1']:.3f} ({imp:+.1f}%)")
stats_lines.append(f"Hybrid-PSO vs default SVM: test AUC {hyb_te['AUC']:.3f} vs "
                   f"{svc_default_te['AUC']:.3f}")
with open(f"{RES}/statistical_tests.txt", "w") as f:
    f.write("\n".join(stats_lines) + "\n")
print("\n".join(stats_lines))

# ------------------------------------------------------------------ 7) charts
plt.rcParams.update({"font.size": 10})
C4 = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

# 7.1 convergence (mean best-so-far across runs)
fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
for (name, cur), col in zip(log_curves.items(), C4):
    m = cur.mean(axis=0)
    s = cur.std(axis=0)
    ax.plot(range(1, IT+1), m, color=col, label=name)
    ax.fill_between(range(1, IT+1), m-s, m+s, color=col, alpha=0.15)
ax.set_xlabel("Iteration"); ax.set_ylabel("Best fitness so far (CV F1)")
ax.set_title("Convergence of metaheuristics (mean ± std over 10 runs)")
ax.grid(alpha=0.3); ax.legend(loc="lower right")
fig.savefig(f"{RES}/fig_convergence.png", dpi=150); plt.close(fig)

# 7.2 model comparison bars (test)
plot_df = final_df.set_index("Model")[["Accuracy", "F1", "AUC"]]
fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
plot_df.plot(kind="bar", ax=ax, width=0.75, color=["#8ecae6", "#2196f3", "#0b3954"])
ax.set_ylabel("Score (hold-out test)"); ax.set_ylim(0.4, 1.0)
ax.set_title("Baseline vs metaheuristic-optimized models (Pima test set)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
ax.grid(axis="y", alpha=0.3)
for cont in ax.containers:
    ax.bar_label(cont, fmt="%.2f", fontsize=6, padding=1)
fig.savefig(f"{RES}/fig_model_comparison.png", dpi=150); plt.close(fig)

# 7.3 ROC curves on test
fig, ax = plt.subplots(figsize=(5.6, 4.8), constrained_layout=True)
roc_specs = [("SVM (RBF default)", pipe(SVC(probability=True, random_state=RS)), X_tr, X_te),
             ("KNN-FS(bGWO)", pipe(KNeighborsClassifier(5)),
              X_tr.iloc[:, np.where(opt_best['bGWO-FS']['best']['sol'].astype(int)==1)[0]],
              X_te.iloc[:, np.where(opt_best['bGWO-FS']['best']['sol'].astype(int)==1)[0]]),
             ("SVM-PSO tuned", pipe(SVC(C=C if False else 10**opt_best['PSO-SVM']['best']['sol'][0],
                                        gamma=10**opt_best['PSO-SVM']['best']['sol'][1],
                                        probability=True, random_state=RS)), X_tr, X_te),
             ("Hybrid-PSO", pipe(SVC(C=10**opt_best['Hyb-PSO']['best']['sol'][D],
                                     gamma=10**opt_best['Hyb-PSO']['best']['sol'][D+1],
                                     probability=True, random_state=RS)),
              X_tr.iloc[:, cols], X_te.iloc[:, cols])]
for (label, m, Xtr_, Xte_), col in zip(roc_specs, C4):
    m.fit(Xtr_, y_tr)
    p = m.predict_proba(Xte_)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, p)
    ax.plot(fpr, tpr, color=col, label=f"{label} (AUC={roc_auc_score(y_te, p):.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves (test set)")
ax.legend(loc="lower right"); ax.grid(alpha=0.3)
fig.savefig(f"{RES}/fig_roc.png", dpi=150); plt.close(fig)

# 7.4 feature-selection frequency
fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
xw = np.arange(D)
ax.bar(xw - 0.2, fs_freq["bGWO"], 0.4, label="bGWO-FS", color="#2ca02c")
ax.bar(xw + 0.2, fs_freq["bPSO"], 0.4, label="bPSO-FS", color="#d62728")
ax.set_xticks(xw); ax.set_xticklabels(FEATS, rotation=30, ha="right")
ax.set_ylabel("Selection frequency (10 runs)")
ax.set_title("Feature-selection stability across independent runs")
ax.legend(); ax.grid(axis="y", alpha=0.3); ax.set_ylim(0, 1.05)
fig.savefig(f"{RES}/fig_feature_selection.png", dpi=150); plt.close(fig)

# 7.5 confusion matrix of hybrid model
hyb_cols = np.where(opt_best["Hyb-PSO"]["best"]["sol"][:D] > 0.5)[0]
m = pipe(SVC(C=10**opt_best['Hyb-PSO']['best']['sol'][D],
             gamma=10**opt_best['Hyb-PSO']['best']['sol'][D+1],
             probability=True, random_state=RS))
m.fit(X_tr.iloc[:, hyb_cols], y_tr)
cm = confusion_matrix(y_te, m.predict(X_te.iloc[:, hyb_cols]))
fig, ax = plt.subplots(figsize=(4.2, 3.8), constrained_layout=True)
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["Pred 0", "Pred 1"]); ax.set_yticklabels(["True 0", "True 1"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=13)
ax.set_title("Hybrid-PSO model - confusion matrix (test)")
fig.colorbar(im, ax=ax)
fig.savefig(f"{RES}/fig_confusion_matrix.png", dpi=150); plt.close(fig)

# ------------------------------------------------------------------ summary
total_min = (time.time() - t0) / 60
with open(f"{RES}/results_summary.txt", "w") as f:
    f.write(f"Total pipeline runtime: {total_min:.1f} min\n")
    f.write(f"Train/Test: {len(X_tr)}/{len(X_te)} (stratified, random_state={RS})\n")
    f.write(f"CV: 5-fold stratified; fitness = CV F1 (FS: minus {FS_PEN}*frac_selected)\n")
    f.write("\nBest solutions:\n")
    bm = opt_best["bGWO-FS"]["best"]["sol"].astype(int)
    bp = opt_best["bPSO-FS"]["best"]["sol"].astype(int)
    f.write(f"  bGWO-FS features : {[FEATS[i] for i in np.where(bm==1)[0]]}\n")
    f.write(f"  bPSO-FS features : {[FEATS[i] for i in np.where(bp==1)[0]]}\n")
    f.write(f"  PSO-SVM params   : C={10**opt_best['PSO-SVM']['best']['sol'][0]:.3f}, "
            f"gamma={10**opt_best['PSO-SVM']['best']['sol'][1]:.5f}\n")
    f.write(f"  Hyb-PSO          : features={[FEATS[i] for i in hyb_cols]}, "
            f"C={10**opt_best['Hyb-PSO']['best']['sol'][D]:.3f}, "
            f"gamma={10**opt_best['Hyb-PSO']['best']['sol'][D+1]:.5f}\n")
print(f"\nDONE in {total_min:.1f} min. Results in {RES}")
