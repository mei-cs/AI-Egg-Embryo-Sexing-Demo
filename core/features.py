# -*- coding: utf-8 -*-
"""
特征提取模块 —— 三层特征体系
  A. 蛋体形态特征 (MDPI Animals 2025, Zhang & Jacobs):
     长径/短径/面积/离心率/extent
  B. 血管网络特征 (CSDN 2025 参考文章):
     分形维(盒计数法)/血管总长/分叉点数/血管密度
  C. 血线纹理特征 (祝志慧等 2018 农业工程学报):
     灰度共生矩阵 GLCM: 能量/对比度/相关性/熵/均匀度
  D. 血管对称性指数 (胚胎血管发育生物学: 公胚血管网络更趋双侧对称)
"""
import cv2
import numpy as np

FEATURE_NAMES = [
    "egg_length", "egg_width", "egg_area", "eccentricity", "extent",
    "fractal_dim", "vessel_total_length", "branch_points", "vessel_density",
    "symmetry_index",
    "glcm_energy", "glcm_contrast", "glcm_correlation",
    "glcm_entropy", "glcm_homogeneity",
]

ROI_SIZE = 256  # 血管分析统一缩放尺度


def _normalize_roi(bgr: np.ndarray, egg_mask: np.ndarray):
    """按蛋体外接矩形裁剪 ROI，并缩放到统一尺寸，保证特征尺度一致。"""
    ys, xs = np.where(egg_mask > 0)
    if len(xs) < 50:
        raise ValueError("未检测到蛋体，请上传照光清晰的鸡蛋图片")
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    roi_bgr = bgr[y0:y1 + 1, x0:x1 + 1]
    roi_mask = egg_mask[y0:y1 + 1, x0:x1 + 1]
    h, w = roi_mask.shape
    scale = ROI_SIZE / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    roi_mask = cv2.resize(roi_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    roi_gray = cv2.resize(roi_gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas_mask = np.zeros((ROI_SIZE, ROI_SIZE), np.uint8)
    canvas_gray = np.zeros((ROI_SIZE, ROI_SIZE), np.uint8)
    oy, ox = (ROI_SIZE - nh) // 2, (ROI_SIZE - nw) // 2
    canvas_mask[oy:oy + nh, ox:ox + nw] = roi_mask
    canvas_gray[oy:oy + nh, ox:ox + nw] = roi_gray
    return canvas_gray, canvas_mask


# ---------------- A. 形态特征 ----------------
def morphology_features(egg_mask: np.ndarray) -> dict:
    cnts, _ = cv2.findContours(egg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    (cx, cy), (MA, ma), angle = cv2.fitEllipse(cnt)
    length, width = max(MA, ma), min(MA, ma)
    a, b = length / 2.0, width / 2.0
    ecc = float(np.sqrt(max(1e-9, 1 - (b * b) / (a * a))))   # 离心率
    x, y, w, h = cv2.boundingRect(cnt)
    extent = area / float(w * h)                              # 面积/外接矩形面积
    return {
        "egg_length": float(length),
        "egg_width": float(width),
        "egg_area": area,
        "eccentricity": ecc,
        "extent": float(extent),
    }


# ---------------- B. 血管网络特征 ----------------
def fractal_dimension(binary: np.ndarray) -> float:
    """盒计数法分形维：log(N) - log(1/s) 拟合斜率（文献[1]核心指标）。"""
    img = (binary > 0).astype(np.uint8)
    n = min(img.shape)
    sizes = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    sizes = [s for s in sizes if s < n]
    counts = []
    for s in sizes:
        h, w = img.shape
        nh, nw = h // s, w // s
        crop = img[:nh * s, :nw * s]
        blocks = crop.reshape(nh, s, nw, s).sum(axis=(1, 3))
        counts.append(int(np.count_nonzero(blocks)))
    log_inv = np.log(1.0 / np.array(sizes, dtype=float))
    log_n = np.log(np.array(counts, dtype=float) + 1e-9)
    if len(sizes) < 3 or np.std(log_inv) < 1e-9:
        return 0.0
    slope = float(np.polyfit(log_inv, log_n, 1)[0])
    return slope


def skeleton(binary: np.ndarray) -> np.ndarray:
    """Zhang-Suen 细化（向量化实现），将血管掩码细化为单像素骨架。"""
    img = (binary > 0).astype(np.uint8)
    if img.sum() == 0:
        return img

    def clear_pass(im: np.ndarray, step: int) -> np.ndarray:
        P2 = im[:-2, 1:-1]; P3 = im[:-2, 2:]; P4 = im[1:-1, 2:]; P5 = im[2:, 2:]
        P6 = im[2:, 1:-1];  P7 = im[2:, :-2]; P8 = im[1:-1, :-2]; P9 = im[:-2, :-2]
        center = im[1:-1, 1:-1]
        nb = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
        seq = (P2, P3, P4, P5, P6, P7, P8, P9, P2)
        trans = np.zeros(center.shape, np.uint8)
        for k in range(8):
            trans += ((seq[k] == 0) & (seq[k + 1] == 1)).astype(np.uint8)
        if step == 0:
            c1 = (P2 * P4 * P6) == 0
            c2 = (P4 * P6 * P8) == 0
        else:
            c1 = (P2 * P4 * P8) == 0
            c2 = (P2 * P6 * P8) == 0
        mark = (center == 1) & (nb >= 2) & (nb <= 6) & (trans == 1) & c1 & c2
        out = im.copy()
        out[1:-1, 1:-1][mark] = 0
        return out

    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            nxt = clear_pass(np.pad(img, 1), step)
            if np.any(nxt != np.pad(img, 1)):
                changed = True
            img = nxt[1:-1, 1:-1]
    return img


def vessel_features(blood_mask: np.ndarray, egg_mask: np.ndarray,
                    gray_roi: np.ndarray) -> dict:
    # 血管特征统一到参考尺度：蛋体长径归一到 400px（合成图与真实照光图分辨率不同）
    cnts0, _ = cv2.findContours(egg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts0:
        (_, _), (MA0, ma0), _ = cv2.fitEllipse(max(cnts0, key=cv2.contourArea))
        s0 = 400.0 / max(MA0, ma0)
    else:
        s0 = 1.0
    if abs(s0 - 1.0) > 0.05:
        interp = cv2.INTER_AREA if s0 < 1 else cv2.INTER_NEAREST
        blood_mask = cv2.resize(blood_mask, None, fx=s0, fy=s0, interpolation=interp)
        egg_mask = cv2.resize(egg_mask, None, fx=s0, fy=s0, interpolation=interp)
    # 血管总长：所有轮廓周长之和（文献[1]）
    cnts, _ = cv2.findContours(blood_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    total_len = sum(cv2.arcLength(c.astype(np.float32), True) for c in cnts)
    # 血管密度：血管像素占蛋体面积比例（文献[1]提及、被分形维替代但保留为辅助）
    egg_area = float(np.count_nonzero(egg_mask))
    density = float(np.count_nonzero(blood_mask)) / max(egg_area, 1.0)
    # 分叉点：骨架上邻接数>=3 的像素数（文献[1]），向量化统计
    skel = skeleton(cv2.resize(blood_mask, (ROI_SIZE, ROI_SIZE),
                               interpolation=cv2.INTER_NEAREST))
    sp = np.pad(skel, 1)
    nb = (sp[:-2, 1:-1] + sp[:-2, 2:] + sp[1:-1, 2:] + sp[2:, 2:] +
          sp[2:, 1:-1] + sp[2:, :-2] + sp[1:-1, :-2] + sp[:-2, :-2])
    branches = int(np.count_nonzero((skel == 1) & (nb >= 3)))
    # 分形维（文献[1]：母胚比公胚高1.2~1.5倍，区分度最高）
    fdim = fractal_dimension(cv2.resize(blood_mask, (ROI_SIZE, ROI_SIZE),
                                        interpolation=cv2.INTER_NEAREST))
    # 对称性指数：蛋体掩码内左右镜像差异率（公胚血管更对称 -> 值更小）
    flip = cv2.flip(blood_mask, 1)
    diff = cv2.bitwise_xor(blood_mask, flip)
    sym = float(np.count_nonzero(diff)) / max(float(np.count_nonzero(blood_mask)), 1.0)
    return {
        "fractal_dim": float(fdim),
        "vessel_total_length": float(total_len),
        "branch_points": float(branches),
        "vessel_density": density,
        "symmetry_index": sym,
    }


# ---------------- C. GLCM 纹理特征 ----------------
def glcm_features(gray_roi: np.ndarray, egg_mask: np.ndarray) -> dict:
    """手动实现灰度共生矩阵（文献[2]：能量/对比度/相关性/熵/均匀度）。
    0/45/90/135 四方向、d=1，对称归一化后取均值。"""
    roi = gray_roi.astype(np.float32)
    roi[egg_mask == 0] = np.nan
    valid = roi[~np.isnan(roi)]
    if valid.size < 100:
        valid = gray_roi.flatten().astype(np.float32)
    lo, hi = np.percentile(valid, [2, 98])
    q = np.clip((roi - lo) / max(hi - lo, 1e-6), 0, 1)
    q[egg_mask == 0] = 0
    levels = 8
    quant = (q * (levels - 1)).astype(np.uint8)
    h, w = quant.shape
    acc = np.zeros((levels, levels), np.float64)
    offsets = [(0, 1), (1, 1), (1, 0), (1, -1)]
    for dy, dx in offsets:
        y0, y1 = max(0, -dy), min(h, h - dy)
        x0, x1 = max(0, -dx), min(w, w - dx)
        a = quant[y0:y1, x0:x1].ravel()
        b = quant[y0 + dy:y1 + dy, x0 + dx:x1 + dx].ravel()
        m = egg_mask[y0:y1, x0:x1].ravel().astype(bool)
        if m.sum() < 10:
            continue
        np.add.at(acc, (a[m], b[m]), 1.0)
        np.add.at(acc, (b[m], a[m]), 1.0)   # 对称化
    acc /= max(acc.sum(), 1e-9)
    i, j = np.mgrid[0:levels, 0:levels]
    energy = float(np.sum(acc ** 2))
    contrast = float(np.sum(acc * (i - j) ** 2))
    entropy = float(-np.sum(acc * np.log(acc + 1e-12)))
    homogeneity = float(np.sum(acc / (1.0 + (i - j) ** 2)))
    px, py = acc.sum(axis=1), acc.sum(axis=0)
    mx, my = float(np.sum(i[:, 0] * px)), float(np.sum(j[0, :] * py))
    sx = float(np.sqrt(max(np.sum(((i[:, 0] - mx) ** 2) * px), 1e-12)))
    sy = float(np.sqrt(max(np.sum(((j[0, :] - my) ** 2) * py), 1e-12)))
    if sx < 1e-9 or sy < 1e-9:
        correlation = 1.0
    else:
        correlation = float(np.sum(acc * (i - mx) * (j - my)) / (sx * sy))
    return {
        "glcm_energy": energy,
        "glcm_contrast": contrast,
        "glcm_correlation": correlation,
        "glcm_entropy": entropy,
        "glcm_homogeneity": homogeneity,
    }


def extract_all(bgr: np.ndarray, egg_mask: np.ndarray, blood_mask: np.ndarray) -> dict:
    gray_roi, mask_roi = _normalize_roi(bgr, egg_mask)
    feats = {}
    feats.update(morphology_features(egg_mask))
    feats.update(vessel_features(blood_mask, egg_mask, gray_roi))
    feats.update(glcm_features(gray_roi, mask_roi))
    return feats
