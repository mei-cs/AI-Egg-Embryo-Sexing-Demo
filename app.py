# -*- coding: utf-8 -*-
"""
鸡蛋胚胎性别识别系统 —— Flask 后端
功能：用户注册/登录、照光图片上传识别（SVM核心模型）、历史记录、模型信息。
存储：SQLite（users / sessions / records），上传图片存磁盘。
运行：监听 PORT 环境变量，绑定 0.0.0.0（发布为在线应用）。
"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from functools import wraps

import cv2
import joblib
import numpy as np
from flask import Flask, g, jsonify, request, send_from_directory

from core.features import FEATURE_NAMES, extract_all
from core.preprocess import preprocess
from core.verify_candling import REJECT_MESSAGE, candling_check

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE, "data", "egg_system.db")
UPLOAD_DIR = os.path.join(BASE, "data", "uploads")
MODEL_PATH = os.path.join(BASE, "models", "egg_svm.joblib")
META_PATH = os.path.join(BASE, "models", "model_meta.json")
SAMPLE_DIR = os.path.join(BASE, "static", "samples")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

app = Flask(__name__, static_folder=None)

# ---------------- 数据库 ----------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  username TEXT UNIQUE NOT NULL,
  password_hash TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions(
  token TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS records(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER NOT NULL,
  image_path TEXT NOT NULL,
  vis_path TEXT NOT NULL,
  mask_path TEXT NOT NULL,
  sex TEXT NOT NULL,
  confidence REAL NOT NULL,
  features_json TEXT NOT NULL,
  created_at REAL NOT NULL
);
"""

def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.executescript(SCHEMA)
    return g.db

@app.teardown_appcontext
def _close(_exc):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()

def hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 100_000).hex()

# ---------------- 鉴权 ----------------
# 说明：线上托管代理会重写 Authorization 请求头，纯 Bearer 方案会全部 401；
# 因此令牌采用「无状态 HMAC 签名」并支持 Cookie 双通道传递：
#   1) Authorization: Bearer <token>   （本地/常规反代环境）
#   2) Cookie: egg_sex_token=<token>   （同源请求自动携带，<img> 标签也能过鉴权）
SECRET_PATH = os.path.join(BASE, "data", "secret_key")

def _load_secret() -> str:
    """签名密钥持久化到磁盘：应用重启/重新部署后已签发的令牌依然有效。"""
    os.makedirs(os.path.dirname(SECRET_PATH), exist_ok=True)
    if not os.path.exists(SECRET_PATH):
        with open(SECRET_PATH, "w", encoding="utf-8") as f:
            f.write(secrets.token_hex(32))
    with open(SECRET_PATH, "r", encoding="utf-8") as f:
        return f.read().strip()

SECRET_KEY = _load_secret()
COOKIE_NAME = "egg_sex_token"

def make_token(uid: int, username: str) -> str:
    """生成 HMAC-SHA256 无状态签名令牌：payload_b64.signature。"""
    payload = json.dumps({"uid": uid, "username": username, "iat": int(time.time())},
                         separators=(",", ":"))
    p64 = base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")
    sig = hmac.new(SECRET_KEY.encode(), p64.encode(), hashlib.sha256).hexdigest()
    return f"{p64}.{sig}"

def parse_token(tok: str):
    """验签并解析令牌，失败返回 None。"""
    try:
        p64, sig = tok.rsplit(".", 1)
        expect = hmac.new(SECRET_KEY.encode(), p64.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expect):
            return None
        pad = "=" * (-len(p64) % 4)
        data = json.loads(base64.urlsafe_b64decode(p64 + pad))
        if isinstance(data, dict) and "uid" in data and "username" in data:
            return data
        return None
    except Exception:  # noqa: BLE001
        return None

def _lookup_user(tok: str):
    """按令牌解析用户；签名令牌直接验签（仅回查 users 表确认账号仍在），
    兼容旧版随机令牌走 sessions 表。"""
    if not tok:
        return None
    if "." in tok:                                   # 新版签名令牌
        data = parse_token(tok)
        if not data:
            return None
        row = db().execute("SELECT id, username FROM users WHERE id=?",
                           (data["uid"],)).fetchone()
        if row and row["username"] == data["username"]:
            return {"id": row["id"], "username": row["username"]}
        return None
    row = db().execute(                              # 旧版随机令牌兼容
        "SELECT u.id, u.username FROM sessions s JOIN users u ON u.id=s.user_id "
        "WHERE s.token=?", (tok,)).fetchone()
    if row:
        return {"id": row["id"], "username": row["username"]}
    return None

def require_auth(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        # Cookie 优先：线上托管代理会向 Authorization 头注入自身凭证（垃圾值），
        # 若 Authorization 优先则 Cookie 永远轮不到；本地开发场景 Cookie 缺失时
        # 再回退到 Authorization: Bearer <token>。
        tok = request.cookies.get(COOKIE_NAME, "").strip()
        if not tok:
            tok = request.headers.get("Authorization", "").replace("Bearer ", "").strip()
        user = _lookup_user(tok)
        if not user:
            msg = ("未登录，请先登录或注册" if not tok
                   else "登录状态已失效，请重新登录")
            return jsonify({"error": msg}), 401
        g.user = user
        return fn(*args, **kwargs)
    return wrapper

# ---------------- 页面 ----------------
@app.get("/")
def index():
    return send_from_directory(os.path.join(BASE, "templates"), "index.html")

@app.get("/tech")
def tech():
    return send_from_directory(os.path.join(BASE, "templates"), "tech.html")

@app.get("/static/<path:p>")
def static_files(p):
    return send_from_directory(os.path.join(BASE, "static"), p)

# ---------------- 用户接口 ----------------
@app.post("/api/register")
def register():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    if not (2 <= len(username) <= 20):
        return jsonify({"error": "用户名需为2~20个字符"}), 400
    if len(password) < 6:
        return jsonify({"error": "密码至少6位"}), 400
    salt = secrets.token_bytes(16)
    try:
        db().execute(
            "INSERT INTO users(username, password_hash, created_at) VALUES(?,?,?)",
            (username, hash_password(password, salt) + ":" + salt.hex(), time.time()))
        db().commit()
    except sqlite3.IntegrityError:
        return jsonify({"error": "用户名已存在"}), 400
    return login_inner(username, password)

@app.post("/api/login")
def login():
    data = request.get_json(silent=True) or {}
    return login_inner((data.get("username") or "").strip(),
                       data.get("password") or "")

def login_inner(username: str, password: str):
    row = db().execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    if not row:
        return jsonify({"error": "用户不存在"}), 400
    stored, salt_hex = row["password_hash"].split(":")
    if hash_password(password, bytes.fromhex(salt_hex)) != stored:
        return jsonify({"error": "密码错误"}), 400
    token = make_token(row["id"], row["username"])
    resp = jsonify({"token": token, "username": row["username"]})
    # 双通道：响应头 Set-Cookie 兜底（代理不剥 Cookie；<img> 标签请求也靠它过鉴权）
    resp.set_cookie(COOKIE_NAME, token, max_age=7 * 24 * 3600,
                    httponly=False, samesite="Lax", path="/")
    return resp

@app.get("/api/me")
@require_auth
def me():
    return jsonify({"username": g.user["username"]})

# ---------------- 核心识别接口 ----------------
def _to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()

@app.post("/api/predict")
@require_auth
def predict():
    if "image" not in request.files:
        return jsonify({"error": "请上传图片文件"}), 400
    file = request.files["image"]
    data = file.read()
    if len(data) > 15 * 1024 * 1024:
        return jsonify({"error": "图片不能超过15MB"}), 400
    try:
        res = preprocess(data)
        feats = extract_all(res["bgr"], res["egg_mask"], res["blood_mask"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception:  # noqa: BLE001
        return jsonify({"error": "图像处理失败，请确认上传的是清晰的鸡蛋照光图片"}), 400

    # ---- 照蛋图合规校验：非"暗光透光血管图"一律拒绝（证件照/风景照/普通蛋照等）----
    ok_img, why = candling_check(res["bgr"])
    if not ok_img:
        return jsonify({"error": f"{REJECT_MESSAGE}（原因：{why}）"}), 400

    x = np.array([[feats[k] for k in FEATURE_NAMES]], dtype=np.float64)

    # ---- 双模型软融合：按血管密度计算"照光权重" w ----
    mode_req = (request.form.get("mode") or "auto").lower()
    vd = feats["vessel_density"]
    thr = META["routing"]["threshold"]
    if mode_req == "candling":
        w = 1.0
        reason = "手动指定：照光血管模式（权重 w=1.0）"
    elif mode_req == "morphology":
        w = 0.0
        reason = "手动指定：蛋体形态模式（权重 w=0.0）"
    else:
        # 逻辑sigmoid软路由：血管密度超过阈值越多，血管模型权重越大
        w = float(1.0 / (1.0 + np.exp(-(vd - thr) * 60)))
        w = round(min(max(w, 0.0), 1.0), 3)
        reason = (f"自动软路由：血管密度 {vd:.3f} vs 阈值 {thr} → "
                  f"血管模型权重 w={w:.2f}，形态模型权重 {1-w:.2f}")

    pA = MODEL_A.predict_proba(x[:, MODEL_A_IDX])[0]
    pB = MODEL_B.predict_proba(x[:, MODEL_B_IDX])[0]
    # 类别对齐（classes_ 可能顺序不同），统一换算成 P(F=母胚)
    pA_f = float(pA[list(MODEL_A.classes_).index(1)])
    pB_f = float(pB[list(MODEL_B.classes_).index(1)])
    pF = w * pB_f + (1 - w) * pA_f
    sex = "F" if pF >= 0.5 else "M"
    confidence = pF if sex == "F" else 1 - pF

    dominant_b = w >= 0.5
    mmeta = META["model_B"] if dominant_b else META["model_A"]
    model_used = (f"{META['model_B']['name']}（主导，w={w:.2f}）" if dominant_b
                  else f"{META['model_A']['name']}（主导，w={1-w:.2f}）")

    # 可视化：蛋体轮廓 + 血线掩码叠加
    vis = res["bgr"].copy()
    cnts, _ = cv2.findContours(res["egg_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        cv2.drawContours(vis, [max(cnts, key=cv2.contourArea)], -1, (0, 200, 255), 4)
    overlay = res["bgr"].copy()
    overlay[res["blood_mask"] > 0] = (0, 60, 255)
    vis_vessel = cv2.addWeighted(overlay, 0.55, res["bgr"], 0.45, 0)

    ts = int(time.time() * 1000)
    img_path = os.path.join(UPLOAD_DIR, f"u{g.user['id']}_{ts}.jpg")
    vis_path = os.path.join(UPLOAD_DIR, f"u{g.user['id']}_{ts}_vis.jpg")
    mask_path = os.path.join(UPLOAD_DIR, f"u{g.user['id']}_{ts}_mask.jpg")
    cv2.imwrite(img_path, res["bgr"])
    cv2.imwrite(vis_path, vis_vessel)
    cv2.imwrite(mask_path, cv2.bitwise_not(res["blood_mask"]))

    cur = db().execute(
        "INSERT INTO records(user_id, image_path, vis_path, mask_path, sex, "
        "confidence, features_json, created_at) VALUES(?,?,?,?,?,?,?,?)",
        (g.user["id"], img_path, vis_path, mask_path, sex, confidence,
         json.dumps(feats, ensure_ascii=False), time.time()))
    db().commit()
    rid = cur.lastrowid

    return jsonify({
        "record_id": rid,
        "sex": sex,
        "sex_label": "母胚 (Female)" if sex == "F" else "公胚 (Male)",
        "confidence": round(confidence * 100, 1),
        "model_accuracy": round(mmeta["cv_mean_accuracy"] * 100, 1),
        "model_used": model_used,
        "route_reason": reason,
        "model_probs": {
            "A_real_prob_F": round(pA_f, 4),
            "B_vessel_prob_F": round(pB_f, 4),
            "blend_w": w,
            "blended_prob_F": round(pF, 4),
        },
        "features": {k: round(float(v), 4) for k, v in feats.items()},
        "pixels": {
            "img": int(res["bgr"].shape[0] * res["bgr"].shape[1]),
            "egg": int((res["egg_mask"] > 0).sum()),
            "blood": int((res["blood_mask"] > 0).sum()),
        },
        "images": {
            "original": _to_b64(img_path),
            "vessel_overlay": _to_b64(vis_path),
            "blood_mask": _to_b64(mask_path),
        },
    })

# ---------------- 历史记录 ----------------
@app.get("/api/history")
@require_auth
def history():
    rows = db().execute(
        "SELECT id, sex, confidence, created_at, image_path FROM records "
        "WHERE user_id=? ORDER BY created_at DESC LIMIT 200",
        (g.user["id"],)).fetchall()
    items = [{
        "id": r["id"],
        "sex": r["sex"],
        "sex_label": "母胚" if r["sex"] == "F" else "公胚",
        "confidence": round(r["confidence"] * 100, 1),
        "created_at": r["created_at"],
        "thumb": "/api/thumb/" + os.path.basename(r["image_path"]),
    } for r in rows]
    return jsonify({"items": items})

@app.get("/api/history/<int:rid>")
@require_auth
def history_detail(rid: int):
    r = db().execute("SELECT * FROM records WHERE id=? AND user_id=?",
                     (rid, g.user["id"])).fetchone()
    if not r:
        return jsonify({"error": "记录不存在"}), 404
    return jsonify({
        "id": r["id"], "sex": r["sex"],
        "sex_label": "母胚 (Female)" if r["sex"] == "F" else "公胚 (Male)",
        "confidence": round(r["confidence"] * 100, 1),
        "created_at": r["created_at"],
        "features": json.loads(r["features_json"]),
        "images": {
            "original": _to_b64(r["image_path"]),
            "vessel_overlay": _to_b64(r["vis_path"]),
            "blood_mask": _to_b64(r["mask_path"]),
        },
    })

@app.delete("/api/history/<int:rid>")
@require_auth
def history_delete(rid: int):
    r = db().execute("SELECT * FROM records WHERE id=? AND user_id=?",
                     (rid, g.user["id"])).fetchone()
    if not r:
        return jsonify({"error": "记录不存在"}), 404
    for p in (r["image_path"], r["vis_path"], r["mask_path"]):
        try:
            os.remove(p)
        except OSError:
            pass
    db().execute("DELETE FROM records WHERE id=?", (rid,))
    db().commit()
    return jsonify({"ok": True})

@app.get("/api/thumb/<path:name>")
@require_auth
def thumb(name: str):
    return send_from_directory(UPLOAD_DIR, name)

# ---------------- 模型信息 / 示例图片 ----------------
@app.get("/api/model-info")
def model_info():
    return jsonify(META)

@app.get("/api/samples")
def samples():
    # 白名单方式返回内置示例（真实照蛋照片；部署沙盒可能残留历史文件，不依赖目录列举）
    names = ["sample_real_1.jpg", "sample_real_2.jpg", "sample_real_3.jpg"]
    items = ["/static/samples/" + n for n in names
             if os.path.exists(os.path.join(SAMPLE_DIR, n))]
    return jsonify({"items": items})

# ---------------- 启动 ----------------
_A = joblib.load(os.path.join(BASE, "models", "model_A_real.joblib"))
_B = joblib.load(os.path.join(BASE, "models", "model_B_vessel.joblib"))
MODEL_A, MODEL_A_IDX = _A["pipeline"], _A["feature_idx"]
MODEL_B, MODEL_B_IDX = _B["pipeline"], _B["feature_idx"]
with open(META_PATH, encoding="utf-8") as f:
    META = json.load(f)

# 预置演示账号（方便评委直接体验）
_conn = sqlite3.connect(DB_PATH)
_conn.executescript(SCHEMA)
_row = _conn.execute("SELECT id FROM users WHERE username='demo'").fetchone()
if not _row:
    _salt = secrets.token_bytes(16)
    _conn.execute(
        "INSERT INTO users(username, password_hash, created_at) VALUES(?,?,?)",
        ("demo", hash_password("123456", _salt) + ":" + _salt.hex(), time.time()))
    _conn.commit()
_conn.close()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, threaded=True)
