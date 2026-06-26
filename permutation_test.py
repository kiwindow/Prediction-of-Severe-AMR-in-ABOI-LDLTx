import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from data_prep import load_data

RNG = 42
N_PERM = 1000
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

# Best model + observed AUC from the comparison step
cmp = pd.read_csv("model_comparison.csv")
best = cmp.iloc[0]["Model"]
obs_auc = float(cmp.iloc[0]["ROC_AUC"])
print(f"Best model: {best} | observed ROC-AUC={obs_auc:.3f}")

loo = LeaveOneOut()
rng = np.random.default_rng(RNG)
perm_aucs = []
for i in range(N_PERM):
    yp = rng.permutation(y)
    pr = cross_val_predict(models[best], X, yp, cv=loo, method="predict_proba")[:, 1]
    perm_aucs.append(roc_auc_score(yp, pr))
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{N_PERM} done", flush=True)
perm_aucs = np.array(perm_aucs)
pval = (np.sum(perm_aucs >= obs_auc) + 1) / (len(perm_aucs) + 1)
print(f"Permutation test ({best}): observed AUC={obs_auc:.3f}, perm-mean={perm_aucs.mean():.3f}, p={pval:.3f}")

pd.DataFrame([dict(model=best, observed_AUC=obs_auc, perm_mean=perm_aucs.mean(),
                   n_perm=N_PERM, p_value=pval)]).round(4).to_csv("permutation_test.csv", index=False)
print("Saved: permutation_test.csv")
