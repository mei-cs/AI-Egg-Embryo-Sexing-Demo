# -*- coding: utf-8 -*-
"""端到端冒烟测试：启动 Flask 测试客户端，走一遍 注册→登录→预测→历史→删除"""
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["PORT"] = "5000"

import app as appmod  # noqa: E402

client = appmod.app.test_client()

# 注册 + 登录（用户名带时间戳，重复运行不冲突；已存在则直接登录）
import time
uname = "tester%d" % int(time.time())
r = client.post("/api/register", json={"username": uname, "password": "abc12345"})
if r.status_code != 200:
    r = client.post("/api/login", json={"username": uname, "password": "abc12345"})
assert r.status_code == 200, r.get_data(as_text=True)
token = r.get_json()["token"]
H = {"Authorization": "Bearer " + token}
print("register/login ok")

# 模型信息
r = client.get("/api/model-info")
meta = r.get_json()
print("model A cv:", meta["model_A"]["cv_mean_accuracy"],
      "| model B cv:", meta["model_B"]["cv_mean_accuracy"],
      "| threshold:", meta["routing"]["threshold"])

# 预测：auto 模式（真实照蛋示例图，走生产默认路由）
with open(os.path.join(appmod.BASE, "static", "samples", "sample_real_1.jpg"), "rb") as f:
    data = f.read()
r = client.post("/api/predict", data={"image": (io.BytesIO(data), "e.jpg"),
                                      "mode": "auto"}, headers=H)
res = r.get_json()
assert r.status_code == 200, res
print("predict auto(real_1):", res["sex"], res["confidence"], "% |", res["model_used"][:30])

# 预测：candling 模式（真实照蛋图，强制走照光模型路由）
with open(os.path.join(appmod.BASE, "static", "samples", "sample_real_2.jpg"), "rb") as f:
    data2 = f.read()
r = client.post("/api/predict", data={"image": (io.BytesIO(data2), "s.jpg"),
                                      "mode": "candling"}, headers=H)
res2 = r.get_json()
assert r.status_code == 200, res2
print("predict candling(real_2):", res2["sex"], res2["confidence"], "% |", res2["route_reason"][:50])

# 历史
r = client.get("/api/history", headers=H)
items = r.get_json()["items"]
print("history items:", len(items))
rid = items[0]["id"]
r = client.get(f"/api/history/{rid}", headers=H)
assert r.status_code == 200
r = client.delete(f"/api/history/{rid}", headers=H)
assert r.status_code == 200
print("detail+delete ok")

# 页面
for path in ("/", "/tech"):
    r = client.get(path)
    assert r.status_code == 200, path
print("pages ok")
print("ALL SMOKE TESTS PASSED")
