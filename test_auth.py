# -*- coding: utf-8 -*-
"""鉴权双通道回归测试：header 通道 + cookie 通道（模拟线上代理剥 Authorization 的场景）"""
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import app  # noqa: E402

ok = True

def check(name, cond, detail=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + ("  " + detail if detail else ""))
    if not cond:
        ok = False

c = app.test_client()

# 1. 无 token -> 401 未登录
r = c.get("/api/me")
j = r.get_json()
check("no-token 401", r.status_code == 401 and "未登录" in j["error"], j["error"])

# 2. 垃圾 token -> 401 已失效
r = c.get("/api/me", headers={"Authorization": "Bearer deadbeef.deadbeef"})
j = r.get_json()
check("garbage-token 401", r.status_code == 401 and "失效" in j["error"], j["error"])

# 3. 登录 -> 200 + Set-Cookie + 签名 token（含一个点号）
r = c.post("/api/login", json={"username": "demo", "password": "123456"})
j = r.get_json()
tok = j.get("token", "")
check("login 200", r.status_code == 200 and len(tok) > 20, "token_len=%d" % len(tok))
check("token is signature format", tok.count(".") == 1)
check("Set-Cookie present", "egg_sex_token=" in (r.headers.get("Set-Cookie") or ""))

# 4. header 通道
r = c.get("/api/me", headers={"Authorization": "Bearer " + tok})
check("header-channel /api/me", r.status_code == 200 and r.get_json()["username"] == "demo")

# 5. cookie 通道（模拟代理剥掉 Authorization：不带 header）
r = c.get("/api/me", headers={"Cookie": "egg_sex_token=" + tok})
check("cookie-channel /api/me", r.status_code == 200 and r.get_json()["username"] == "demo")

# 6. 注册新用户 -> 直接可登录（签名令牌，无 sessions 依赖）
import time
uname = "t%d" % int(time.time())
r = c.post("/api/register", json={"username": uname, "password": "abc12345"})
check("register 200", r.status_code == 200)
r = c.post("/api/login", json={"username": uname, "password": "abc12345"})
tok2 = r.get_json()["token"]
r = c.get("/api/me", headers={"Cookie": "egg_sex_token=" + tok2})
check("new-user cookie-channel", r.status_code == 200 and r.get_json()["username"] == uname)

# 7. predict 走 cookie 通道（无 Authorization header）
sample = os.path.join("static", "samples", "sample_real_1.jpg")
with open(sample, "rb") as f:
    img_bytes = f.read()
r = c.post("/api/predict",
           data={"image": (io.BytesIO(img_bytes), "s.jpg"), "mode": "auto"},
           content_type="multipart/form-data",
           headers={"Cookie": "egg_sex_token=" + tok})
check("cookie-channel /api/predict", r.status_code == 200, str(r.status_code))

# 8. thumb 走 cookie 通道（模拟 <img> 标签请求）
if r.status_code == 200:
    j = r.get_json()
    # 从返回图片路径直接构造 thumb 名（predict 保存的是 u{uid}_{ts}.jpg）
    rec = c.get("/api/history", headers={"Cookie": "egg_sex_token=" + tok}).get_json()
    if rec["items"]:
        thumb = rec["items"][0]["thumb"]
        r2 = c.get(thumb, headers={"Cookie": "egg_sex_token=" + tok})
        check("cookie-channel thumb", r2.status_code == 200 and r2.mimetype.startswith("image"))
    else:
        check("cookie-channel thumb", False, "no history item")
    # 9. 无任何凭证访问 thumb -> 401（用全新 client，避免 cookie jar 自动携带）
    c2 = app.test_client()
    r3 = c2.get(thumb)
    check("thumb no-auth 401", r3.status_code == 401)

print("RESULT:", "ALL PASS" if ok else "HAS FAILURES")
sys.exit(0 if ok else 1)
