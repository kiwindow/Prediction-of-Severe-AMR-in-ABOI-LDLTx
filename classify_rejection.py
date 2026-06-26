import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, balanced_accuracy_score, f1_score
from data_prep import load_data

RNG = 42
X, y, feat = load_data()
print(f"n={len(y)}, features={X.shape[1]}, positives={y.sum()} ({y.mean()*100:.0f}%)")

def pipe(model, scale=True):
    steps = [("sc", StandardScaler())] if scale else []
    return Pipeline(steps + [("m", model)])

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

loo = LeaveOneOut()
rows = []
oof_store = {}
for name, clf in models.items():
    # pooled out-of-fold probabilities via LOOCV
    proba = cross_val_predict(clf, X, y, cv=loo, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y, proba)
    ap = average_precision_score(y, proba)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    sens = tp/(tp+fn) if (tp+fn) else np.nan
    spec = tn/(tn+fp) if (tn+fp) else np.nan
    bacc = balanced_accuracy_score(y, pred)
    f1 = f1_score(y, pred, zero_division=0)
    rows.append(dict(Model=name, ROC_AUC=auc, PR_AUC=ap, BalAcc=bacc, Sens=sens, Spec=spec, F1=f1,
                     TP=tp, FP=fp, FN=fn, TN=tn))
    oof_store[name] = proba

res = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
pd.set_option("display.width", 200, "display.max_columns", 20)
print("\n===== LOOCV pooled performance (sorted by ROC-AUC) =====")
print(res.round(3).to_string(index=False))

best = res.iloc[0]["Model"]
print(f"\nBest by ROC-AUC: {best}")

res.round(4).to_csv("model_comparison.csv", index=False)
print("Saved: model_comparison.csv")

# Permutation test for the best model's AUC (is it better than chance given tiny n?)
rng = np.random.default_rng(RNG)
obs_auc = res.iloc[0]["ROC_AUC"]
perm_aucs = []
for i in range(1000):
    yp = rng.permutation(y)
    pr = cross_val_predict(models[best], X, yp, cv=loo, method="predict_proba")[:, 1]
    perm_aucs.append(roc_auc_score(yp, pr))
perm_aucs = np.array(perm_aucs)
pval = (np.sum(perm_aucs >= obs_auc) + 1) / (len(perm_aucs) + 1)
print(f"Permutation test (best model): observed AUC={obs_auc:.3f}, perm-mean={perm_aucs.mean():.3f}, p={pval:.3f}")
pd.DataFrame([dict(model=best, observed_AUC=obs_auc, perm_mean=perm_aucs.mean(), p_value=pval)]).round(4).to_csv("permutation_test.csv", index=False)
print("Saved: permutation_test.csv")

# Refit best model on full data -> feature importance / coefficients (descriptive only)
clf = models[best].fit(X, y)
m = clf.named_steps["m"]
if hasattr(m, "coef_"):
    imp = pd.Series(np.ravel(m.coef_), index=feat).sort_values(key=np.abs, ascending=False)
    lbl = "abs(coef) on standardized features"
elif hasattr(m, "feature_importances_"):
    imp = pd.Series(m.feature_importances_, index=feat).sort_values(ascending=False)
    lbl = "feature_importances_"
else:
    imp = None
if imp is not None:
    print(f"\nTop 10 features ({best}, {lbl}):")
    print(imp.head(10).round(4).to_string())
