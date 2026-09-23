# -*- coding: utf-8 -*-
"""
照蛋图合规校验 —— 判定上传图片是否为"暗光下鸡蛋被光源透照的血管图"。

背景：识别管线（Otsu 分割 + 血管特征 + SVM）只对照蛋透光图有意义；
对证件照/风景照/普通蛋体照片硬跑管线会输出无意义结果。

判据（基于正负例实测校准，见 probe_features.py）：
  1) 必须存在明显透光亮区（V>150 像素占比 ≥ 0.5%）；
  2) 亮区不能铺满画面（V>150 占比 ≤ 60%，排除白底证件照/截图/风景亮图）；
  3) 亮且饱和(S>60)的像素中，橙红色相带(H∈[2,32])占比 ≥ 55%
     —— 真实照蛋图 0.93~1.00；白底蛋照/证件照/蓝天等全部 ≤0.21，分隔显著。
注意：不使用"暗背景占比"作硬判据——孵化场照蛋背景（纸箱/其他蛋）也可能较亮。
"""
import cv2
import numpy as np

_BRIGHT_MIN_RATIO = 0.005    # 透光亮区最小占比
_BRIGHT_MAX_RATIO = 0.60     # 亮区上限（防证件照/白底/截图）
_ORANGE_MIN_FRAC = 0.55      # 亮且饱和像素中橙红带最低占比
_ORANGE_LO, _ORANGE_HI = 2, 32   # 橙红~橙黄色相带（OpenCV H 0~179）

REJECT_MESSAGE = ("上传图片不符合要求：请上传暗光环境下、用光源透照鸡蛋、"
                  "能看清内部血管的照蛋图片")


def candling_check(bgr: np.ndarray):
    """判定是否为照蛋透光图。返回 (ok: bool, reason: str)。"""
    h, w = bgr.shape[:2]
    if max(h, w) > 640:                      # 统计用小图即可
        sc = 640 / max(h, w)
        bgr = cv2.resize(bgr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)

    bright = val > 150
    bright_ratio = float(bright.mean())
    if bright_ratio < _BRIGHT_MIN_RATIO:
        return False, "未检测到明显的透光亮区"

    if bright_ratio > _BRIGHT_MAX_RATIO:
        return False, "画面大面积过亮，不是暗光透光照蛋"

    sel = bright & (sat > 60)
    if int(sel.sum()) < 50:
        return False, "透光亮区颜色信息不足"
    hist = np.bincount(hue[sel].ravel(), minlength=180)
    orange_frac = float(hist[_ORANGE_LO:_ORANGE_HI].sum() / max(hist.sum(), 1))
    if orange_frac < _ORANGE_MIN_FRAC:
        return False, "透光区主色不是橙红色，不像鸡蛋透光"

    return True, "ok"
