# -*- coding: utf-8 -*-
"""
图像预处理模块 —— 鸡蛋照光(验蛋)图像
方法来源：
  [1] CSDN《给鸡蛋做"B超"：用Python破解胚胎性别密码》
      - 灰度化 + 高斯滤波(7x7) + 自适应阈值
  [2] 祝志慧等, 基于种蛋图像血线特征和深度置信网络的早期鸡胚雌雄识别,
      农业工程学报, 2018, 34(6):197-203
      - 中值滤波 / CLAHE(限制对比度自适应直方图均衡化) / Otsu(最大类间方差) /
        形态学处理 / 八连通域去噪
"""
import cv2
import numpy as np


def read_gray(image_bytes: bytes) -> np.ndarray:
    """从字节流读取图像并转灰度。"""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码图像，请上传 JPG/PNG/BMP 格式的图片")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


def denoise(gray: np.ndarray) -> np.ndarray:
    """中值滤波去蛋壳噪点（文献[2]），再高斯模糊(7x7)平滑光照（文献[1]）。"""
    med = cv2.medianBlur(gray, 5)
    blurred = cv2.GaussianBlur(med, (7, 7), 0)
    return blurred


def enhance_contrast(blurred: np.ndarray) -> np.ndarray:
    """CLAHE 限制对比度自适应直方图均衡化，凸显血线纹理（文献[2]）。"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(blurred)


def segment_egg_roi(blurred: np.ndarray) -> np.ndarray:
    """
    最大类间方差(Otsu)阈值分割蛋体轮廓（文献[2]思想）。
    照光图像中蛋体为亮区、背景为暗区；随后在候选亮连通域中挑选"最像蛋"的一块：
      - 排除与图像边缘接触的物体（标尺/卡尺/支架等）
      - 在前 5 大候选中按长宽比 1.05~1.80 与凸度筛选，取面积最大者
    返回 0/255 掩码。
    """
    _, otsu = cv2.threshold(blurred, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    # 八连通域分析（文献[2]）
    num, labels, stats, _ = cv2.connectedComponentsWithStats(otsu, connectivity=8)
    if num <= 1:
        return otsu
    H, W = otsu.shape
    cands = []
    for i in range(1, num):
        x, y, w, h, area = (int(stats[i, cv2.CC_STAT_LEFT]),
                            int(stats[i, cv2.CC_STAT_TOP]),
                            int(stats[i, cv2.CC_STAT_WIDTH]),
                            int(stats[i, cv2.CC_STAT_HEIGHT]),
                            int(stats[i, cv2.CC_STAT_AREA]))
        touches_border = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
        if touches_border or area < 0.005 * H * W:
            continue
        ar = w / max(h, 1)
        if not (1.05 <= max(ar, 1 / ar) <= 1.80):
            continue
        cands.append((area, i))
    if not cands:   # 兜底：全图最大连通域
        cands = [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, num)]
        cands.sort(reverse=True)
        cands = cands[:1]
    cands.sort(reverse=True)
    best = cands[0][1]
    mask = np.where(labels == best, 255, 0).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))   # 去除壳边缘高光环
    return mask


def extract_blood_lines(enhanced: np.ndarray, egg_mask: np.ndarray) -> np.ndarray:
    """
    血线(血管)分割：自适应阈值（文献[1]）+ 形态学 + 连通域去噪（文献[2]）。
    照光图中血管/血线比周围组织暗，adaptiveThreshold 捕捉暗细结构。
    """
    th = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 15, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    th = cv2.bitwise_and(th, egg_mask)          # 只保留蛋体内区域
    # 八连通域去噪：剔除面积极小的碎片
    num, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    clean = np.zeros_like(th)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 12:
            clean[labels == i] = 255
    return clean


def preprocess_bytes(image_bytes: bytes) -> dict:
    """从字节流执行完整预处理。"""
    img_bgr, gray = read_gray(image_bytes)
    return _pipeline(img_bgr)


def _pipeline(img_bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = denoise(gray)
    enhanced = enhance_contrast(blurred)
    egg_mask = segment_egg_roi(blurred)
    blood_mask = extract_blood_lines(enhanced, egg_mask)
    return {
        "bgr": img_bgr,
        "gray": gray,
        "blurred": blurred,
        "enhanced": enhanced,
        "egg_mask": egg_mask,
        "blood_mask": blood_mask,
    }


MAX_SIDE = 1280   # 处理尺寸上限（仅性能限流；MDPI 数据集约 1080px，不受影响）


def standardize(image_bytes: bytes) -> dict:
    """
    预处理入口：
    - 保留原始像素尺度（文献[3]协议：固定拍摄距离下，蛋的绝对像素尺寸
      携带性别相关的物理大小信息，不可归一化掉）
    - 仅当图片过大时等比缩放限流，保证服务性能
    """
    res = preprocess_bytes(image_bytes)
    h, w = res["bgr"].shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        resized = cv2.resize(res["bgr"], None, fx=s, fy=s,
                             interpolation=cv2.INTER_AREA)
        res = _pipeline(resized)
        res["downscale"] = s     # 记录缩放系数，供尺度相关特征还原
    else:
        res["downscale"] = 1.0
    return res


def preprocess(image_bytes: bytes) -> dict:
    """兼容别名。"""
    return standardize(image_bytes)
