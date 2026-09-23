# -*- coding: utf-8 -*-
"""
生成内置示例照光图片（6张：3偏雌 + 3偏雄），视觉上贴近真实验蛋照光图。

真实感要素（光度渲染全面重做）：
  - 暗室环境 + 暗角（vignette）
  - 琥珀色半透明透光蛋体（中心亮、边缘渐暗、壳缘暗环）
  - 蛋壳低频斑驳纹理（mottling）+ 随机深色斑点（speckles）
  - 钝端气室淡暗斑
  - 胚盘暗斑（孵化第4天"蜘蛛期"中心）+ 卵黄膜弧线
  - 血管：暗红棕色、由粗到细自然锥削、带皮下扩散晕影（乘法调暗而非硬画线）
  - 传感器噪声 + 轻微失焦

关键约束：血管树几何参数完全取自 core/synth.py 的训练分布（模型B 的训练口径），
蛋体尺寸/位置范围与训练一致，仅重做光度表现，保证特征提取后仍落在模型分布内。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.synth import _draw_vessel, _egg_shape, _gender_params  # noqa: E402

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "samples")
os.makedirs(BASE, exist_ok=True)
H = W = 560

# 血管三通道衰减保留率（B, G, R）：R 衰减最少 → 血管呈暗红棕而非死黑
KEEP_CORE = (0.30, 0.45, 0.72)     # 血管核心（σ1 模糊层）
KEEP_HALO = (0.55, 0.68, 0.82)     # 血管晕影（σ5 模糊层，皮下扩散感）
# 胚盘暗斑同口径（暗红棕而非蓝灰）：三通道衰减量
EMB_DIM = (0.58, 0.50, 0.36)


def _smooth_noise(shape, small_h, sigma, rng):
    """低频平滑噪声场，均值0方差1。"""
    small = rng.normal(0, 1, (small_h, int(small_h * shape[1] / shape[0])))
    field = cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), sigma)
    return field / (field.std() + 1e-9)


def generate_realistic(sex: str, rng: np.random.Generator) -> np.ndarray:
    """生成一张逼真照光图（BGR）。sex: 'M' / 'F'。"""
    xx, yy = np.mgrid[0:H, 0:W]

    # ---- 暗室背景：近黑 + 极弱环境光 + 背景噪声 ----
    lum = np.full((H, W), rng.uniform(6, 11), np.float32)
    lum += 5 * np.exp(-(((xx - H / 2) ** 2 + (yy - W / 2) ** 2)) / (2 * (H / 2.1) ** 2))

    # ---- 蛋体（几何参数与训练一致）----
    (cx, cy), (a, b), rot = _egg_shape(H, W, rng)
    theta = np.deg2rad(rot)
    xr = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
    yr = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
    rr = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
    inside = (rr < 1.0).astype(np.float32)
    edge = cv2.GaussianBlur(inside, (0, 0), 1.2)          # 蛋缘柔化
    inside_s = np.clip(edge, 0, 1)

    # 半透明透光：中心亮、往边缘渐暗（光穿过蛋体后被吸收）
    glow = np.exp(-(rr ** 2) / 0.55)
    egg_brightness = rng.uniform(170, 200)
    lum = lum * (1 - inside_s) + (lum + egg_brightness * glow) * inside_s

    # 蛋壳低频斑驳（透光不均匀）±6%
    mott = 1 + 0.06 * _smooth_noise((H, W), 12, 10, rng)
    lum *= (1 - inside_s) + inside_s * mott

    # 壳缘暗环：壳厚吸光（rr 0.80→1.0 平滑压暗 45%）
    rim = np.clip((rr - 0.80) / 0.20, 0, 1) ** 1.4
    lum *= 1 - 0.45 * rim * inside_s

    # 钝端气室淡暗斑（空气不透光，第4天气室尚小）
    ax = cx + 0.05 * a
    ay = cy - b * 0.72
    arr = np.sqrt(((xx - ax) / (0.30 * a)) ** 2 + ((yy - ay) / (0.17 * b)) ** 2)
    air = np.exp(-(arr ** 2) / 0.8)
    lum *= 1 - 0.22 * air * inside_s

    # ---- 胚胎点与血管树（几何与训练同源）----
    p = _gender_params(sex, rng)
    ex = int(cx + rng.uniform(-0.15, 0.15) * a)
    ey = int(cy - b * rng.uniform(0.15, 0.35))

    vessel_img = np.zeros((H, W, 3), np.uint8)
    white = (255, 255, 255)
    for side_angle in (np.deg2rad(rng.uniform(150, 175)), np.deg2rad(rng.uniform(5, 30))):
        _draw_vessel(vessel_img, (ex, ey), side_angle, p["thickness"],
                     p["max_depth"], p, rng, white)

    # 卵黄膜周围细血管弧线（两性都有）
    arc_img = np.zeros((H, W, 3), np.uint8)
    for _ in range(rng.integers(3, 7)):
        r0 = rng.uniform(0.55, 0.9) * b
        ang0 = rng.uniform(0, 2 * np.pi)
        ang1 = ang0 + rng.uniform(0.5, 1.8)
        pts = [(int(cx + r0 * np.cos(t)), int(cy + r0 * 0.9 * np.sin(t)))
               for t in np.linspace(ang0, ang1, 24)]
        cv2.polylines(arc_img, [np.array(pts)], False, white, 1, cv2.LINE_AA)

    # 血管 alpha：核心层（σ1 皮下扩散）+ 晕影层（σ5 投影感）
    v_alpha = cv2.GaussianBlur(vessel_img.max(axis=2).astype(np.float32) / 255.0, (0, 0), 1.0)
    h_alpha = cv2.GaussianBlur(v_alpha, (0, 0), 5.0) * 0.55
    a_alpha = cv2.GaussianBlur(arc_img.max(axis=2).astype(np.float32) / 255.0, (0, 0), 1.4) * 0.35
    v_alpha = np.clip(v_alpha + a_alpha, 0, 1) * inside_s
    h_alpha = h_alpha * inside_s

    # 胚盘暗斑：中心浓 + 外围微环（蜘蛛期胚盘）
    er = np.sqrt(((xx - ex) / (0.12 * b)) ** 2 + ((yy - ey) / (0.12 * b)) ** 2)
    emb = np.exp(-(er ** 2) / 0.9)
    ring = np.exp(-((er - 1.6) ** 2) / 0.25) * 0.5
    emb_a = np.clip(emb + ring, 0, 1) * inside_s

    # ---- 合成 RGB：乘法调暗（保留暖色调）----
    r_egg = rng.uniform(198, 225)          # R 基色（琥珀暖光）
    g_egg = r_egg * rng.uniform(0.78, 0.84)
    b_egg = r_egg * rng.uniform(0.34, 0.42)
    img = np.empty((H, W, 3), np.float32)
    for c, base_c in enumerate((b_egg, g_egg, r_egg)):
        ch = lum * (base_c / 200.0)
        # 晕影层（轻微）→ 血管核心层 → 胚盘，逐层乘法调暗
        ch *= 1 - h_alpha * (1 - KEEP_HALO[c])
        ch *= 1 - v_alpha * (1 - KEEP_CORE[c])
        ch *= 1 - emb_a * EMB_DIM[c]
        img[:, :, c] = ch

    # 壳面随机深色斑点（speckles）
    n_spk = int(rng.integers(26, 48))
    spk = np.zeros((H, W), np.float32)
    for _ in range(n_spk):
        while True:
            sx = int(rng.uniform(0, W)); sy = int(rng.uniform(0, H))
            if rr[sy, sx] < 0.90:
                break
        cv2.circle(spk, (sx, sy), int(rng.uniform(1, 2.4)), rng.uniform(0.15, 0.35), -1)
    spk = cv2.GaussianBlur(spk, (0, 0), 0.8)
    img *= 1 - spk[:, :, None] * inside_s[:, :, None]

    # ---- 暗角 + 噪声 + 轻失焦 ----
    vig = 1 - 0.30 * np.clip(((xx - H / 2) ** 2 + (yy - W / 2) ** 2) / (2 * (0.72 * H) ** 2), 0, 1)
    img *= vig[:, :, None]
    img += rng.normal(0, rng.uniform(2.5, 4.5), img.shape).astype(np.float32)
    out = np.clip(img, 0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (0, 0), 0.6)
    return out


# 6 张示例：几何参数均在 _gender_params 训练分布内（每样本独立种子，可复现）
# seed 经 verify_samples.py 逐张验证：性别符合设计且 auto 模式正确路由血管模型
PLAN = [("sample_F1.jpg", "F", 20260913),
        ("sample_F2.jpg", "F", 20261920),
        ("sample_F3.jpg", "F", 20262913),
        ("sample_M1.jpg", "M", 20263913),
        ("sample_M2.jpg", "M", 20264913),
        ("sample_M3.jpg", "M", 20265920)]

# 删除旧示例（/api/samples 直接列目录，旧图必须移除）
for old in os.listdir(BASE):
    if old.lower().endswith((".jpg", ".jpeg", ".png")):
        os.remove(os.path.join(BASE, old))
        print("removed", old)

for name, sex, seed in PLAN:
    img = generate_realistic(sex, np.random.default_rng(seed))
    cv2.imwrite(os.path.join(BASE, name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", name, sex, "seed", seed)
print("done")
