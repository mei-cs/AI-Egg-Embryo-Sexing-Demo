# -*- coding: utf-8 -*-
"""分割质量可视化 + 模型A补充实验（形状指数/朴素贝叶斯/单隐层MLP）"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.preprocess import standardize  # noqa: E402
from core.features import morphology_features, FEATURE_NAMES  # noqa: E402
from train_model import load_labels, load_image  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))

# ---- 1. 分割可视化 ----
vis_dir = os.path.join(BASE, "debug_vis")
os.makedirs(vis_dir, exist_ok=True)
for no in (1, 20, 54, 100, 121, 140):
    data = load_image(no)
    if data is None:
        continue
    res = standardize(data)
    vis = res["bgr"].copy()
    cnts, _ = cv2.findContours(res["egg_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        cv2.drawContours(vis, [max(cnts, key=cv2.contourArea)], -1, (0, 200, 255), 5)
    fm = morphology_features(res["egg_mask"])
    cv2.putText(vis, f"egg{no} L={fm['egg_length']:.0f} W={fm['egg_width']:.0f} "
                f"ecc={fm['eccentricity']:.2f} ext={fm['extent']:.2f}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 120), 2)
    h, w = vis.shape[:2]
    cv2.imwrite(os.path.join(vis_dir, f"vis_egg{no}.jpg"),
                cv2.resize(vis, (w // 2, h // 2)))
print("vis saved")

# ---- 2. 补充实验 ----
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

labels = load_labels()
rows = []
for no, sex in sorted(labels.items()):
    data = load_image(no)
    if data is None:
        continue
    try:
        res = standardize(data)
        fm = morphology_features(res["egg_mask"])
        L, W = fm["egg_length"], fm["egg_width"]
        extra = {
            "aspect": L / max(W, 1),
            "perimeter": float(cv2.arcLength(
                max(cv2.findContours(res["egg_mask"], cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_NONE)[0],
                    key=cv2.contourArea), True)),
            "roundness": 4 * np.pi * fm["egg_area"] /
                         max(cv2.arcLength(
                             max(cv2.findContours(res["egg_mask"], cv2.RETR_EXTERNAL,
                                                  cv2.CHAIN_APPROX_NONE)[0],
                                 key=cv2.contourArea), True) ** 2, 1),
        }
        rows.append(([fm["egg_length"], fm["egg_width"], fm["egg_area"],
                      fm["eccentricity"], fm["extent"], extra["aspect"],
                      extra["perimeter"], extra["roundness"]],
                     1 if sex == "F" else 0))
    except Exception as e:  # noqa: BLE001
        print("skip", no, e)
X = np.array([r[0] for r in rows])
y = np.array([r[1] for r in rows])
print("n =", len(y))
cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    "GNB": GaussianNB(),
    "MLP(100,)": MLPClassifier(hidden_layer_sizes=(100,), max_iter=4000,
                               random_state=0),
    "MLP(50,)": MLPClassifier(hidden_layer_sizes=(50,), max_iter=4000,
                              random_state=0),
    "GB deep": GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                          random_state=0),
    "GB shallow": GradientBoostingClassifier(n_estimators=150, max_depth=1,
                                             random_state=0),
    "RF": RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                 random_state=0),
    "SVM-rbf C=1": SVC(kernel="rbf", C=1, gamma="scale"),
}
for name, m in models.items():
    accs = cross_val_score(make_pipeline(StandardScaler(), m), X, y, cv=cv,
                           scoring="accuracy")
    print(f"morph8 {name:12s} {accs.mean():.4f} ±{accs.std():.4f} "
          f"{np.round(accs, 3).tolist()}")
