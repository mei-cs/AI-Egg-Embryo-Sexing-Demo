# -*- coding: utf-8 -*-
"""快速流水线自检：3张真实图 + 2张合成图"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.preprocess import standardize
from core.features import extract_all, FEATURE_NAMES
from core.synth import generate_candling

BASE = os.path.dirname(os.path.abspath(__file__))

for no in (1, 54, 100):
    p = os.path.join(BASE, "data", "raw", f"egg_{no}.jpg")
    if not os.path.exists(p):
        p = os.path.join(BASE, "data", "raw", f"egg_{no}.JPG")
    with open(p, "rb") as f:
        data = f.read()
    t0 = time.time()
    res = standardize(data)
    feats = extract_all(res["bgr"], res["egg_mask"], res["blood_mask"])
    dt = time.time() - t0
    print(f"egg {no}: ok in {dt:.2f}s  "
          f"len={feats['egg_length']:.0f} dens={feats['vessel_density']:.4f} "
          f"fdim={feats['fractal_dim']:.3f}")
    cv2.imwrite(os.path.join(BASE, f"debug_egg{no}.jpg"),
                cv2.resize(res["bgr"], None, fx=0.4, fy=0.4))

rng = np.random.default_rng(1)
for sex in ("M", "F"):
    img = generate_candling(sex, rng)
    ok, buf = cv2.imencode(".jpg", img)
    t0 = time.time()
    res = standardize(buf.tobytes())
    feats = extract_all(res["bgr"], res["egg_mask"], res["blood_mask"])
    dt = time.time() - t0
    print(f"synth {sex}: ok in {dt:.2f}s  "
          f"len={feats['egg_length']:.0f} dens={feats['vessel_density']:.4f} "
          f"fdim={feats['fractal_dim']:.3f}")
    cv2.imwrite(os.path.join(BASE, f"debug_synth_{sex}.jpg"), img)
print("all good")
