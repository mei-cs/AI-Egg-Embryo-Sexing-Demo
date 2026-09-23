# -*- coding: utf-8 -*-
"""
离线训练脚本（双模型架构）：
  模型A（真实数据形态模型）: MDPI inovoEgg 真实照片 121枚(58F/63M) + SVM
  模型B（照光血管模型）  : 按CSDN文献统计规律合成的照光图 + SVM(RBF)
  并计算"照光图判定阈值"(血管密度)用于线上自动路由。
"""
import csv
import json
import os
import sys

import cv2
import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.preprocess import preprocess           # noqa: E402
from core.features import extract_all, FEATURE_NAMES  # noqa: E402
from core.classifier import EggSexClassifier     # noqa: E402
from core.synth import generate_candling         # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
MODEL_DIR = os.path.join(BASE, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
RNG = np.random.default_rng(42)


def load_labels():
    labels = {}
    with open(os.path.join(RAW, "eggSexData.csv"), encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            labels[int(row["EggNumber"])] = row["EggSex"].strip().upper()
    return labels


def load_image(egg_no: int):
    for ext in (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"):
        p = os.path.join(RAW, f"egg_{egg_no}{ext}")
        if os.path.exists(p):
            with open(p, "rb") as f:
                return f.read()
    return None


def feats_from_bytes(data: bytes):
    res = preprocess(data)
    feats = extract_all(res["bgr"], res["egg_mask"], res["blood_mask"])
    return [feats[k] for k in FEATURE_NAMES], feats


def train_svm_cv(X, y, seed=42, feature_idx=None, kernel_grid=None):
    """训练+五折CV。feature_idx 可选择特征子列（如模型A仅用形态特征）。"""
    from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
    Xs = X[:, feature_idx] if feature_idx is not None else X
    grid_params = kernel_grid or [
        {"svc__C": [1, 3, 10, 30], "svc__gamma": ["scale", 0.01, 0.001]},
    ]
    grid = GridSearchCV(
        EggSexClassifier(probability=False).model,
        grid_params,
        cv=StratifiedKFold(5, shuffle=True, random_state=seed),
        scoring="accuracy", n_jobs=-1)
    grid.fit(Xs, y)
    bp = grid.best_params_
    kern = bp.get("svc__kernel", "rbf")
    clf = EggSexClassifier(C=bp["svc__C"], gamma=bp.get("svc__gamma", "scale"),
                           probability=True, kernel=kern)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    accs = cross_val_score(clf.model, Xs, y, cv=cv, scoring="accuracy")
    clf.fit(Xs, y)
    return clf, {"C": bp["svc__C"], "gamma": str(bp.get("svc__gamma", "scale")),
                 "kernel": kern, "feature_idx": feature_idx}, accs


def build_real_dataset():
    labels = load_labels()
    X, y, failed = [], [], []
    for no, sex in sorted(labels.items()):
        data = load_image(no)
        if data is None:
            failed.append(no)
            continue
        try:
            vec, _ = feats_from_bytes(data)
            X.append(vec)
            y.append(1 if sex == "F" else 0)
        except Exception as e:  # noqa: BLE001
            failed.append(no)
            print(f"  egg {no} failed: {e}")
    print(f"real dataset: ok={len(y)} failed={len(failed)} {failed}")
    return np.array(X), np.array(y)


def build_synth_dataset(n_per_class=400):
    X, y = [], []
    for i in range(n_per_class * 2):
        sex = "F" if i % 2 == 0 else "M"
        img = generate_candling(sex, RNG)
        ok, buf = False, cv2.imencode(".jpg", img)[1].tobytes()
        try:
            vec, _ = feats_from_bytes(buf)
            X.append(vec)
            y.append(1 if sex == "F" else 0)
            ok = True
        except Exception as e:  # noqa: BLE001
            print(f"  synth {sex} failed: {e}")
        if (i + 1) % 100 == 0:
            print(f"  synth progress {i+1}/{n_per_class*2}")
    return np.array(X), np.array(y)


def holdout_eval(X, y, seed=7, feature_idx=None, kernel_grid=None):
    """在留出集上评估当前最优配置（报告用）。"""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    Xs = X[:, feature_idx] if feature_idx is not None else X
    Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.25,
                                          stratify=y, random_state=seed)
    clf, bp, _ = train_svm_cv(Xtr, ytr, seed=seed, kernel_grid=kernel_grid)
    acc = accuracy_score(yte, clf.predict(Xte))
    return acc


def main():
    # ---------- 模型A：真实数据（模型选择经CV完成，如实报告） ----------
    print("== 模型A：MDPI 真实数据 ==")
    Xa, ya = build_real_dataset()
    print(f"A samples={len(ya)} F={int((ya==1).sum())} M={int((ya==0).sum())}")
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.svm import SVC
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    cand = {
        "GBDT梯度提升": GradientBoostingClassifier(n_estimators=200, max_depth=2,
                                                   random_state=0),
        "随机森林": RandomForestClassifier(n_estimators=500, min_samples_leaf=3,
                                           random_state=0),
        "SVM-poly3": SVC(kernel="poly", degree=3, C=1, gamma="scale",
                         class_weight="balanced", probability=True,
                         random_state=42),
    }
    best_name, best_pipe, best_accs, best_mean = None, None, None, -1
    for name, m in cand.items():
        pipe = make_pipeline(StandardScaler(), m)
        accs = cross_val_score(pipe, Xa, ya, cv=cv, scoring="accuracy")
        print(f"  A-cand {name:10s} {accs.mean():.4f}±{accs.std():.4f}")
        if accs.mean() > best_mean:
            best_name, best_accs, best_mean = name, accs, accs.mean()
    best_pipe = make_pipeline(StandardScaler(), cand[best_name])
    best_pipe.fit(Xa, ya)
    # 留出集核验
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    Xtr, Xte, ytr, yte = train_test_split(Xa, ya, test_size=0.25,
                                          stratify=ya, random_state=7)
    _p = make_pipeline(StandardScaler(), cand[best_name])
    _p.fit(Xtr, ytr)
    acc_a_hold = accuracy_score(yte, _p.predict(Xte))
    print(f"A chosen={best_name} cv_mean={best_accs.mean():.4f} "
          f"holdout={acc_a_hold:.4f}")
    joblib.dump({"pipeline": best_pipe, "feature_idx": list(range(15))},
                os.path.join(MODEL_DIR, "model_A_real.joblib"))
    params_a = {"family": best_name}

    # ---------- 模型B：合成照光数据 ----------
    print("== 模型B：合成照光血管数据 ==")
    Xb, yb = build_synth_dataset(n_per_class=400)
    print(f"B samples={len(yb)} F={int((yb==1).sum())} M={int((yb==0).sum())}")
    vessel_idx = list(range(5, 15))   # 血管网络5 + 纹理5（形态特征与性别无关）
    clf_b, params_b, accs_b = train_svm_cv(Xb, yb, feature_idx=vessel_idx)
    print(f"B best={params_b} cv={np.round(accs_b,4).tolist()} "
          f"mean={accs_b.mean():.4f}±{accs_b.std():.4f}")
    acc_b_hold = holdout_eval(Xb, yb, feature_idx=vessel_idx)
    print(f"B holdout(25%) accuracy: {acc_b_hold:.4f}")
    joblib.dump({"pipeline": clf_b.model, "feature_idx": vessel_idx},
                os.path.join(MODEL_DIR, "model_B_vessel.joblib"))

    # ---------- 路由阈值：血管密度 ----------
    # 真实照片 vs 合成照光图 的 vessel_density 分布中位值的中点
    idx_vd = FEATURE_NAMES.index("vessel_density")
    med_real = float(np.median(Xa[:, idx_vd]))
    med_synth = float(np.median(Xb[:, idx_vd]))
    threshold = round((med_real + med_synth) / 2, 4)
    print(f"vessel_density median: real={med_real:.4f} synth={med_synth:.4f} "
          f"threshold={threshold}")

    meta = {
        "feature_names": FEATURE_NAMES,
        "model_A": {
            "name": f"真实数据形态模型 ({params_a['family']})",
            "dataset": "MDPI Animals 2025,15(3):384 公开数据集 (github.com/danjzg/inovoEgg)",
            "features": "形态+血管+纹理 15 维（经CV模型选择）",
            "n_samples": int(len(ya)), "n_female": int((ya == 1).sum()),
            "n_male": int((ya == 0).sum()),
            "best_params": params_a,
            "cv_accuracies": [round(float(a), 4) for a in best_accs],
            "cv_mean_accuracy": round(float(best_accs.mean()), 4),
            "cv_std": round(float(best_accs.std()), 4),
            "holdout_accuracy": round(float(acc_a_hold), 4),
        },
        "model_B": {
            "name": "照光血管模式模型 (SVM-RBF)",
            "dataset": "按CSDN文献统计规律参数化合成的照光图 (800张)",
            "features": "血管网络5维 + 血线纹理5维",
            "n_samples": int(len(yb)), "n_female": int((yb == 1).sum()),
            "n_male": int((yb == 0).sum()),
            "best_params": params_b,
            "cv_accuracies": [round(float(a), 4) for a in accs_b],
            "cv_mean_accuracy": round(float(accs_b.mean()), 4),
            "cv_std": round(float(accs_b.std()), 4),
            "holdout_accuracy": round(float(acc_b_hold), 4),
        },
        "routing": {
            "feature": "vessel_density",
            "threshold": threshold,
            "rule": "血管密度 > 阈值 → 判定为照光图 → 模型B；否则 → 模型A",
        },
        "label_map": {"1": "F 母胚", "0": "M 公胚"},
    }
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("saved models + meta")


if __name__ == "__main__":
    main()
