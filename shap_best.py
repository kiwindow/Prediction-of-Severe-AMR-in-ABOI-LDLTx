import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from data_prep import load_data

RNG = 42
X, y, feat = load_data()

def pipe(model, scale=True):
    steps = [("sc", StandardScaler())] if scale else []
    return Pipeline(steps + [("m", model)])

# Same model registry as classify_rejection.py
models = {
 "LogReg (L2)":        pipe(LogisticRegression(penalty="l2", C=1.0, class_weight="balanced", max_iter=5000)),
 "LogReg (L1)":        pipe(LogisticRegression(penalty="l1", C=1.0, solver="liblinear", class_weight="balanced", max_iter=5000)),
 "ElasticNet LR":      pipe(LogisticRegression(penalty="elasticnet", l1_ratio=0.5, C=1.0, solver="saga", class_weight="balanced", max_iter=10000)),
 "LDA":                pipe(LinearDiscriminantAnalysis()),
 "GaussianNB":         pipe(GaussianNB()),
 "kNN (k=5)":          pipe(KNeighborsClassifier(n_neighbors=5)),
 "SVM (linear)":       pipe(SVC(kernel="linear", probability=True, class_weight="balanced", random_state=RNG)),
 "SVM (RBF)":          pipe(SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RNG)),
 "Decision Tree":      pipe(DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=RNG), scale=False),
 "Random Forest":      pipe(RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=RNG), scale=False),
 "Extra Trees":        pipe(ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=RNG), scale=False),
 "Grad Boosting":      pipe(GradientBoostingClassifier(random_state=RNG), scale=False),
}

# Best model by ROC-AUC from the comparison step
best = pd.read_csv("model_comparison.csv").iloc[0]["Model"]
print(f"Best model (SHAP target): {best}")
clf = models[best]
clf.fit(X, y)

# Probability of Severe Rejection (class 1) as the function to explain
f = lambda data: clf.predict_proba(data)[:, 1]

# KernelExplainer (model-agnostic). Background = full data (n=24 is small enough).
explainer = shap.KernelExplainer(f, X, link="identity")
sv = explainer.shap_values(X, nsamples="auto", l1_reg=f"num_features({len(feat)})")
sv = np.array(sv)
print("SHAP values shape:", sv.shape, "| base value:", np.round(explainer.expected_value, 4))

Xp = pd.DataFrame(X, columns=feat)

# ---- Dot plot (beeswarm) ----
plt.figure()
shap.summary_plot(sv, Xp, plot_type="dot", show=False, max_display=15)
plt.title(f"SHAP summary (dot/beeswarm) — {best}, P(Severe Rejection)", fontsize=11)
plt.tight_layout(); plt.savefig("shap_best_dot.png", dpi=150, bbox_inches="tight"); plt.close()

# ---- Bar plot (mean |SHAP|) ----
plt.figure()
shap.summary_plot(sv, Xp, plot_type="bar", show=False, max_display=15)
plt.title(f"SHAP importance (mean |SHAP|) — {best}", fontsize=11)
plt.tight_layout(); plt.savefig("shap_best_bar.png", dpi=150, bbox_inches="tight"); plt.close()

# ranking table
imp = pd.Series(np.abs(sv).mean(0), index=feat).sort_values(ascending=False)
imp.round(5).to_csv("shap_best_importance.csv", header=["mean_abs_SHAP"])
print("\nTop 12 features by mean|SHAP|:")
print(imp.head(12).round(4).to_string())
print("\nSaved: shap_best_dot.png, shap_best_bar.png, shap_best_importance.csv")
