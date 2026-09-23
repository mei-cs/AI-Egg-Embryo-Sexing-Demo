# -*- coding: utf-8 -*-
"""下载 inovoEgg 仓库的全部鸡蛋照光图片（MDPI Animals 2025 公开数据集）"""
import json
import os
import sys
import time
import urllib.request

REPO_API = "https://api.github.com/repos/danjzg/inovoEgg/contents/"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
os.makedirs(OUT_DIR, exist_ok=True)

def fetch(url, binary=False, retries=3):
    req = urllib.request.Request(url, headers={"User-Agent": "egg-sex-project/1.0"})
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            return data if binary else data.decode("utf-8")
        except Exception as e:
            print(f"retry {i+1} for {url}: {e}", flush=True)
            time.sleep(2)
    raise RuntimeError(f"failed: {url}")

def main():
    listing = json.loads(fetch(REPO_API))
    images = [it for it in listing if it["name"].lower().endswith((".jpg", ".jpeg"))]
    print(f"found {len(images)} images", flush=True)
    ok, skip = 0, 0
    for it in images:
        name = it["name"].replace(" ", "_")
        dest = os.path.join(OUT_DIR, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 10000:
            skip += 1
            continue
        data = fetch(it["download_url"], binary=True)
        with open(dest, "wb") as f:
            f.write(data)
        ok += 1
        if ok % 10 == 0:
            print(f"downloaded {ok}...", flush=True)
    print(f"done. new={ok} skipped={skip}", flush=True)

if __name__ == "__main__":
    sys.exit(main())
