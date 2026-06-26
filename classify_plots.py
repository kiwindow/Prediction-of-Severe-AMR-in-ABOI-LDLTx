import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score
from data_prep import load_data

RNG=42
X, y, feat = load_data()

def pipe(m, scale=True):
    s=[("sc",StandardScaler())] if scale else []
    return Pipeline(s+[("m",m)])

top = {
 "SVM (RBF)":     pipe(SVC(kernel="rbf",probability=True,class_weight="balanced",random_state=RNG)),
 "LDA":           pipe(LinearDiscriminantAnalysis()),
 "Extra Trees":   pipe(ExtraTreesClassifier(n_estimators=400,class_weight="balanced",random_state=RNG),scale=False),
 "Random Forest": pipe(RandomForestClassifier(n_estimators=400,class_weight="balanced",random_state=RNG),scale=False),
}
loo=LeaveOneOut()
plt.figure(figsize=(6,6))
for name,clf in top.items():
    p=cross_val_predict(clf,X,y,cv=loo,method="predict_proba")[:,1]
    fpr,tpr,_=roc_curve(y,p); auc=roc_auc_score(y,p)
    plt.plot(fpr,tpr,lw=2,label=f"{name} (AUC={auc:.3f})")
plt.plot([0,1],[0,1],"--",color="gray",lw=1)
plt.xlabel("1 - Specificity (FPR)"); plt.ylabel("Sensitivity (TPR)")
plt.title(f"LOOCV pooled ROC — Severe Rejection classifier (n={len(y)}, {y.sum()} events)")
plt.legend(loc="lower right",fontsize=9); plt.tight_layout()
plt.savefig("roc_curves.png",dpi=150); plt.close()

# interpretable feature ranking: L1-logistic + LDA + ExtraTrees importances
l1 = pipe(LogisticRegression(penalty="l1",C=1.0,solver="liblinear",class_weight="balanced",max_iter=5000)).fit(X,y)
lda = pipe(LinearDiscriminantAnalysis()).fit(X,y)
et = pipe(ExtraTreesClassifier(n_estimators=400,class_weight="balanced",random_state=RNG),scale=False).fit(X,y)
rank = pd.DataFrame({
 "L1_logit_coef": np.ravel(l1.named_steps["m"].coef_),
 "LDA_coef":      np.ravel(lda.named_steps["m"].coef_),
 "ExtraTrees_imp":et.named_steps["m"].feature_importances_,
}, index=feat)
rank["abs_LDA"]=rank["LDA_coef"].abs()
rank=rank.sort_values("ExtraTrees_imp",ascending=False)
rank.round(4).to_csv("feature_ranking.csv")
print("Top 12 features by Extra Trees importance:")
print(rank.head(12).round(4).to_string())
print("\nSaved: roc_curves.png, feature_ranking.csv")
