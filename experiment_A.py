# -*- coding: utf-8 -*-
"""模型A改进实验：多种分类器 x 特征集 的五折CV对比"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_model import build_real_dataset  # noqa: E402
from core.features import FEATURE_NAMES  # noqa: E402

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

X, y = build_real_dataset()
sets = {
    "morph5": list(range(0, 5)),
    "morph5+glcm5": list(range(0, 5)) + list(range(10, 15)),
    "all15": list(range(0, 15)),
    "morph+sym": [0, 1, 2, 3, 4, 9],
}
models = {
    "SVM-rbf": lambda: SVC(kernel="rbf", C=3, gamma="scale", class_weight="balanced"),
    "SVM-poly3": lambda: SVC(kernel="poly", degree=3, C=1, gamma="scale",
                             class_weight="balanced"),
    "SVM-linear": lambda: SVC(kernel="linear", C=0.3, class_weight="balanced"),
    "KNN": lambda: KNeighborsClassifier(9),
    "RandForest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                 random_state=0),
    "GradBoost": lambda: GradientBoostingClassifier(n_estimators=120,
                                                    max_depth=2, random_state=0),
    "MLP-wide": lambda: MLPClassifier(hidden_layer_sizes=(64, 32),
                                      max_iter=3000, random_state=0),
    "LogReg": lambda: LogisticRegression(max_iter=3000, C=0.5),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print(f"{'set':14s}{'model':12s}mean    std")
rows = []
for sname, idx in sets.items():
    Xs = X[:, idx]
    for mname, mk in models.items():
        pipe = make_pipeline(StandardScaler(), mk())
        accs = cross_val_score(pipe, Xs, y, cv=cv, scoring="accuracy")
        rows.append((accs.mean(), sname, mname, accs.std()))
        print(f"{sname:14s}{mname:12s}{accs.mean():.4f}  ±{accs.std():.4f}")
rows.sort(reverse=True)
print("\nTOP5:")
for m, s, mn, sd in rows[:5]:
    print(f"  {s:14s}{mn:12s}{m:.4f} ±{sd:.4f}")
