# -*- coding: utf-8 -*-
"""
合成照光图像生成器 —— 用于训练"血管模式识别模型"(模型B)

公开可下载的带性别标签真实照光数据集目前不可得（Zenodo Korat 数据集受限制访问，
LSCI 数据集 day3-4 信号弱），因此按文献统计规律参数化合成：
  [1] CSDN 2025: 母胚血管分形维比公胚高 1.2~1.5 倍；分形维区分度最高
  [2] 胚胎血管发育生物学: 公胚(ZZ)Extraembryonic 血管网更早呈双侧对称"蜘蛛网"状；
      母胚(ZW)血管更细、分支更繁茂且偏侧不对称
  [3] 祝志慧 2018: LED 照光、血线为暗细结构

生成要素：暗背景 + 光晕 + 半透明亮蛋体 + 从胚胎点出发的递归分形血管树 + 噪声。
性别差异注入：对称概率 / 分支代数 / 分支角度抖动 / 血管粗细与颜色深浅。
"""
import cv2
import numpy as np


def _egg_shape(canvas_h, canvas_w, rng):
    """随机生成蛋体参数：中心、长短轴、旋转角。"""
    a = int(min(canvas_h, canvas_w) * rng.uniform(0.30, 0.36))   # 长半轴
    ratio = rng.uniform(0.72, 0.80)
    b = int(a * ratio)                                            # 短半轴
    cx = int(canvas_w * rng.uniform(0.38, 0.62))
    cy = int(canvas_h * rng.uniform(0.40, 0.60))
    angle = rng.uniform(-25, 25)
    return (cx, cy), (a, b), angle


def _draw_vessel(img, pt, angle, thickness, depth, params, rng, color):
    """递归绘制血管树：沿 angle 生长并按概率分叉。"""
    h, w = img.shape[:2]
    length = params["base_len"] * (params["decay"] ** (params["max_depth"] - depth))
    steps = max(3, int(length / 4))
    x, y = pt
    for _ in range(steps):
        nx = x + length / steps * np.cos(angle)
        ny = y + length / steps * np.sin(angle)
        cv2.line(img, (int(x), int(y)), (int(nx), int(ny)), color,
                 max(1, int(thickness)), cv2.LINE_AA)
        # 轻微卷曲（母胚更卷曲）
        angle += rng.normal(0, params["curl"])
        x, y = nx, ny
        if x < 5 or y < 5 or x > w - 5 or y > h - 5:
            return
    if depth <= 0:
        return
    # 分叉
    n_children = 1 + int(rng.random() < params["branch_prob"])
    base_spread = params["spread"]
    for i in range(n_children + 1):
        if i == 1 and n_children == 1:
            continue
        # 对称分支：公胚大概率生成镜像角（蛛网状）
        if i == 0:
            child_angle = angle + rng.normal(0, base_spread)
        else:
            if rng.random() < params["symmetry"]:
                child_angle = angle - abs(rng.normal(0, base_spread))
            else:
                child_angle = angle + rng.normal(0, base_spread * 2)
        _draw_vessel(img, (x, y), child_angle, thickness * 0.72,
                     depth - 1, params, rng, color)


def _gender_params(sex, rng):
    if sex == "F":   # 母胚：分支更多更深、更卷曲、更不对称 -> 分形维更高(文献:1.2~1.5倍)
        return {
            "max_depth": rng.integers(5, 8),
            "branch_prob": rng.uniform(0.82, 0.98),
            "symmetry": rng.uniform(0.10, 0.30),
            "spread": np.deg2rad(rng.uniform(24, 40)),
            "curl": np.deg2rad(rng.uniform(7, 13)),
            "base_len": rng.uniform(60, 85),
            "decay": 0.70,
            "thickness": rng.uniform(2.0, 3.0),
            "dark": rng.uniform(0.55, 0.75),
        }
    else:            # 公胚：代数少、双侧镜像对称"蜘蛛网"、更放射平直
        return {
            "max_depth": rng.integers(4, 6),
            "branch_prob": rng.uniform(0.40, 0.62),
            "symmetry": rng.uniform(0.78, 0.96),
            "spread": np.deg2rad(rng.uniform(10, 20)),
            "curl": np.deg2rad(rng.uniform(1.5, 4.5)),
            "base_len": rng.uniform(78, 102),
            "decay": 0.80,
            "thickness": rng.uniform(3.0, 4.2),
            "dark": rng.uniform(0.65, 0.85),
        }


def generate_candling(sex: str, rng: np.random.Generator) -> np.ndarray:
    """生成一张合成照光图（BGR）。sex: 'M' / 'F'。"""
    H = W = 560
    canvas = np.zeros((H, W), np.float32)
    # 暗背景 + 轻微渐变
    canvas[:] = rng.uniform(8, 20)
    xx, yy = np.mgrid[0:H, 0:W]
    canvas += 6 * np.exp(-(((xx - H / 2) ** 2 + (yy - W / 2) ** 2) / (2 * (H / 2.2) ** 2)))

    (cx, cy), (a, b), rot = _egg_shape(H, W, rng)
    # 半透明亮蛋体（径向渐变模拟透光）
    theta = np.deg2rad(rot)
    xr = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
    yr = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
    rr = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
    inside = rr < 1.0
    glow = np.exp(-(rr ** 2) / 0.55)                      # 中心亮、边缘暗的光晕
    egg_brightness = rng.uniform(150, 205)
    canvas[inside] += egg_brightness * glow[inside]

    img8 = np.clip(canvas, 0, 255).astype(np.uint8)
    img8 = cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)

    # 胚胎点：偏上部（照光常见位置），从该点长出血管树
    p = _gender_params(sex, rng)
    ex = int(cx + rng.uniform(-0.15, 0.15) * a)
    ey = int(cy - b * rng.uniform(0.15, 0.35))
    vein_color = (int(30 * p["dark"]), int(30 * p["dark"]),
                  int(95 * p["dark"] + 40))               # 暗红血管 (BGR)
    # 血管画在独立图层，最后用蛋体椭圆裁剪，保证血管只存在于蛋内
    vessel_layer = np.zeros_like(img8)
    # 主干：左右两侧对称生长
    for side_angle in (np.deg2rad(rng.uniform(150, 175)), np.deg2rad(rng.uniform(5, 30))):
        _draw_vessel(vessel_layer, (ex, ey), side_angle, p["thickness"],
                     p["max_depth"], p, rng, vein_color)

    # 卵黄膜周围细血管环（随机弧线，两性都有，增加真实性）
    for _ in range(rng.integers(3, 7)):
        r0 = rng.uniform(0.55, 0.9) * b
        ang0 = rng.uniform(0, 2 * np.pi)
        ang1 = ang0 + rng.uniform(0.5, 1.8)
        pts = []
        for t in np.linspace(ang0, ang1, 24):
            pts.append((int(cx + r0 * np.cos(t)), int(cy + r0 * 0.9 * np.sin(t))))
        cv2.polylines(vessel_layer, [np.array(pts)], False,
                      (int(vein_color[0] * 0.7), int(vein_color[1] * 0.7),
                       int(vein_color[2] * 0.7)), 1, cv2.LINE_AA)

    # 用旋转椭圆掩码裁剪血管图层
    egg_mask_l = np.zeros((H, W), np.uint8)
    cv2.ellipse(egg_mask_l, (cx, cy), (a, b), rot, 0, 360, 255, -1)
    vessel_layer[egg_mask_l == 0] = 0
    vm = vessel_layer.sum(axis=2) > 0
    img8[vm] = vessel_layer[vm]

    # 噪声 + 模糊，模拟相机与照光不均
    noise = rng.normal(0, rng.uniform(3, 7), img8.shape)
    img8 = np.clip(img8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    img8 = cv2.GaussianBlur(img8, (3, 3), 0)
    return img8
