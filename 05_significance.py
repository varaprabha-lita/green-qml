"""
05_significance.py — paired bootstrap of the balanced-accuracy gap and DeLong-style
bootstrap of the AUC gap between LogReg (matched) and QSVM-8q on German Credit.
Re-trains both on the same 500/250 split used in 03_quantum.py. ~8-10 min (QSVM kernel).

Run:  python 05_significance.py
"""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import greenqml as g

SEED, NQ, B = 0, 8, 2000
d = np.load("data/prepared.npz"); X, y = d["Xc"], d["yc"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, shuffle=True, stratify=y)
Xtr, ytr, Xte, yte = Xtr[:500], ytr[:500], Xte[:250], yte[:250]

sc = StandardScaler().fit(Xtr)
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
p_lr = lr.predict(sc.transform(Xte)); s_lr = lr.decision_function(sc.transform(Xte))

qtr, qte, _ = g.reduce_for_quantum(Xtr, Xte, NQ, SEED)
from sklearn.svm import SVC
K_tr, _ = g.qsvm_kernel_matrix(qtr, qtr, NQ); K_te, _ = g.qsvm_kernel_matrix(qte, qtr, NQ)
qs = SVC(kernel="precomputed", C=1.0, class_weight="balanced").fit(K_tr, ytr)
p_q = qs.predict(K_te); s_q = qs.decision_function(K_te)

print(f"LogReg  bal-acc {balanced_accuracy_score(yte,p_lr):.3f}  AUC {roc_auc_score(yte,s_lr):.3f}")
print(f"QSVM-8q bal-acc {balanced_accuracy_score(yte,p_q):.3f}  AUC {roc_auc_score(yte,s_q):.3f}")

rng = np.random.default_rng(SEED); dba, dauc = [], []
for _ in range(B):
    i = rng.integers(0, len(yte), len(yte))
    if len(set(yte[i])) < 2: continue
    dba.append(balanced_accuracy_score(yte[i], p_lr[i]) - balanced_accuracy_score(yte[i], p_q[i]))
    dauc.append(roc_auc_score(yte[i], s_lr[i]) - roc_auc_score(yte[i], s_q[i]))
dba, dauc = np.array(dba), np.array(dauc)
for name, dd in [("balanced accuracy", dba), ("AUC", dauc)]:
    lo, hi = np.percentile(dd, [2.5, 97.5]); p = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
    print(f"LogReg - QSVM-8q {name}: diff = {dd.mean():.3f}, 95% CI [{lo:.3f}, {hi:.3f}], two-sided bootstrap p = {p:.3f}")
