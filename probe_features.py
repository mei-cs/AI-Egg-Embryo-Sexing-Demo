# -*- coding: utf-8 -*-
"""探测正负例图像的照蛋特征指标，为校验器阈值校准提供数据。

指标：
  dark_ratio   全图暗像素(V<60)占比            —— 照蛋图在暗光下应显著偏高
  mean_v       全图平均亮度                     —— 照蛋图整体偏暗
  bright_ratio 亮像素(V>150)占比                —— 透光蛋体亮区
  orange_frac  亮且饱和像素中 橙红色相带(H∈[2,32])占比 —— 透光蛋体呈橙红
  cc_frac      亮区最大连通域占全部亮区比例      —— 蛋体应集中成一块
  ar           最大亮区拟合椭圆长宽比            —— 蛋体接近椭圆(1.0~1.9)
"""
import os
import sys

import cv2
import numpy as np


def features(bgr: dict) -> dict:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    dark_ratio = float((v < 60).mean())
    mean_v = float(v.mean())
    bright = v > 150
    bright_ratio = float(bright.mean())
    sel = bright & (s > 60)
    if sel.sum() < 50:
        return {"dark_ratio": dark_ratio, "mean_v": mean_v,
                "bright_ratio": bright_ratio, "orange_frac": 0.0,
                "cc_frac": 0.0, "ar": 0.0}
    hist = np.bincount(h[sel].ravel(), minlength=180)
    orange_frac = float(hist[2:33].sum() / hist.sum())
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        bright.astype(np.uint8), connectivity=8)
    if num > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = stats[big, cv2.CC_STAT_AREA]
        cc_frac = float(area / max(bright.sum(), 1))
        x, y, w, hh = (stats[big, cv2.CC_STAT_LEFT], stats[big, cv2.CC_STAT_TOP],
                       stats[big, cv2.CC_STAT_WIDTH], stats[big, cv2.CC_STAT_HEIGHT])
        ar = max(w, hh) / max(min(w, hh), 1)
    else:
        cc_frac, ar = 0.0, 0.0
    return {"dark_ratio": dark_ratio, "mean_v": mean_v, "bright_ratio": bright_ratio,
            "orange_frac": orange_frac, "cc_frac": cc_frac, "ar": ar}


def load(path):
    img = cv2.imread(path)
    if img is None:
        # 大图缩限，与线上 MAX_SIDE 一致
        raise IOError(path)
    h, w = img.shape[:2]
    if max(h, w) > 1280:
        sc = 1280 / max(h, w)
        img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    return img


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    samples = os.path.join(base, "static", "samples")
    raw = os.path.join(os.path.dirname(base), "egg_dataset_raw")
    rows = []
    # 正例：3 张真实照蛋图
    for f in ("sample_real_1.jpg", "sample_real_2.jpg", "sample_real_3.jpg"):
        rows.append(("POS " + f, features(load(os.path.join(samples, f)))))
    # 负例：白底普通蛋照（数据集抽样 6 张）
    if os.path.isdir(raw):
        imgs = sorted(f for f in os.listdir(raw)
                      if f.lower().endswith((".jpg", ".jpeg", ".png", ".JPG")))[:6]
        for f in imgs:
            try:
                rows.append(("NEG " + f, features(load(os.path.join(raw, f)))))
            except Exception as e:  # noqa: BLE001
                print("skip", f, e)
    # 负例：合成反例
    white = np.full((900, 900, 3), 245, np.uint8)
    rows.append(("NEG pure_white", features(white)))
    sky = np.zeros((900, 900, 3), np.uint8)
    sky[:, :, 0] = 200; sky[:, :, 1] = 160; sky[:, :, 2] = 120
    rows.append(("NEG blue_sky", features(sky)))
    idphoto = np.full((900, 640, 3), (170, 120, 60), np.uint8)   # 蓝底证件照模拟
    cv2.ellipse(idphoto, (320, 330), (150, 200), 0, 0, 360, (110, 160, 220), -1)
    cv2.rectangle(idphoto, (150, 540), (490, 900), (245, 245, 245), -1)
    rows.append(("NEG id_photo", features(idphoto)))
    # 正例补充：合成照光图（若目录中还有）
    for f in sorted(os.listdir(samples)):
        if f.startswith("sample_candling"):
            rows.append(("POS " + f, features(load(os.path.join(samples, f)))))

    print(f"{'case':<28}{'dark':>6}{'meanV':>7}{'bright':>8}{'orange':>8}{'cc':>6}{'ar':>6}")
    for name, ft in rows:
        print(f"{name:<28}{ft['dark_ratio']:>6.2f}{ft['mean_v']:>7.1f}"
              f"{ft['bright_ratio']:>8.3f}{ft['orange_frac']:>8.2f}"
              f"{ft['cc_frac']:>6.2f}{ft['ar']:>6.2f}")
