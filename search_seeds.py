# -*- coding: utf-8 -*-
"""为每张示例搜索合格随机种子：性别符合设计、auto 模式路由到血管模型、置信度达标。
生成即保存图片，最终打印可写回 make_samples.py 的 PLAN 行。"""
import io
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import app  # noqa: E402
from make_samples import BASE, generate_realistic  # noqa: E402

SAMPLES = [("sample_F1.jpg", "F", 65, 0.70), ("sample_F2.jpg", "F", 65, 0.70),
           ("sample_F3.jpg", "F", 65, 0.70), ("sample_M1.jpg", "M", 55, 0.50),
           ("sample_M2.jpg", "M", 55, 0.50), ("sample_M3.jpg", "M", 55, 0.50)]
BASE_SEED = 20260913
MAX_TRY = 60

c = app.test_client()
tok = c.post("/api/login", json={"username": "demo", "password": "123456"}).get_json()["token"]
hdr = {"Cookie": "egg_sex_token=" + tok}

final = []
for i, (name, want, min_conf, min_w) in enumerate(SAMPLES):
    found = None
    for t in range(MAX_TRY):
        seed = BASE_SEED + i * 1000 + t * 7
        img = generate_realistic(want, __import__("numpy").random.default_rng(seed))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        r = c.post("/api/predict",
                   data={"image": (io.BytesIO(buf.tobytes()), name), "mode": "auto"},
                   content_type="multipart/form-data", headers=hdr)
        if r.status_code != 200:
            continue
        j = r.get_json()
        w = j["model_probs"]["blend_w"]
        if j["sex"] == want and j["confidence"] >= min_conf and w >= min_w:
            found = (seed, j["confidence"], w, j["features"]["vessel_density"])
            with open(os.path.join(BASE, name), "wb") as f:
                f.write(buf.tobytes())
            break
    if found:
        seed, conf, w, vd = found
        print(f"OK   {name}  want={want}  seed={seed}  conf={conf}  w={w}  v_den={vd:.4f}")
        final.append(f'("{name}", "{want}", {seed})')
    else:
        print(f"FAIL {name}  want={want}  no seed found in {MAX_TRY} tries")
        sys.exit(1)

print("\nPLAN = [")
for line in final:
    print("        " + line + ",")
print("]")
