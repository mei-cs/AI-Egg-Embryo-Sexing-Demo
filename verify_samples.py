# -*- coding: utf-8 -*-
"""逐张验证内置示例：auto 模式下应路由到血管模型（w>=0.5）且性别符合设计意图。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import app  # noqa: E402

META_THR = 0.0483
SAMPLES = [("sample_F1.jpg", "F"), ("sample_F2.jpg", "F"), ("sample_F3.jpg", "F"),
           ("sample_M1.jpg", "M"), ("sample_M2.jpg", "M"), ("sample_M3.jpg", "M")]

c = app.test_client()
r = c.post("/api/login", json={"username": "demo", "password": "123456"})
tok = r.get_json()["token"]
hdr = {"Cookie": "egg_sex_token=" + tok}

ok = True
print(f"{'sample':<14}{'want':<6}{'got':<5}{'conf':<7}{'v_den':<8}{'w':<7}{'model dominant'}")
for name, want in SAMPLES:
    with open(os.path.join("static", "samples", name), "rb") as f:
        data = f.read()
    r = c.post("/api/predict",
               data={"image": (open(os.path.join("static", "samples", name), "rb"), name),
                     "mode": "auto"},
               content_type="multipart/form-data", headers=hdr)
    if r.status_code != 200:
        print(f"{name:<14}{want:<6}HTTP {r.status_code} {r.get_json().get('error')}")
        ok = False
        continue
    j = r.get_json()
    vd = j["features"]["vessel_density"]
    w = j["model_probs"]["blend_w"]
    dom = "vessel(B)" if w >= 0.5 else "morph(A)"
    good = (j["sex"] == want) and w >= 0.5
    print(f"{name:<14}{want:<6}{j['sex']:<5}{j['confidence']:<7}{vd:<8.4f}{w:<7}{dom}")
    if not good:
        ok = False

print("vessel_density threshold =", META_THR)
print("RESULT:", "ALL PASS" if ok else "HAS FAILURES")
sys.exit(0 if ok else 1)
