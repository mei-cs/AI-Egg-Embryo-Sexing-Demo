# -*- coding: utf-8 -*-
"""通过 codeload tarball 一次性下载 inovoEgg 整个仓库并解压出图片。"""
import io
import json
import os
import sys
import tarfile
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw")
os.makedirs(RAW, exist_ok=True)

URLS = [
    "https://codeload.github.com/danjzg/inovoEgg/tar.gz/refs/heads/main",
    "https://codeload.github.com/danjzg/inovoEgg/tar.gz/refs/heads/master",
]

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "egg-sex-project/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()

def main():
    data = None
    for u in URLS:
        try:
            print("downloading", u, flush=True)
            data = fetch(u)
            print("got", len(data), "bytes", flush=True)
            break
        except Exception as e:
            print("failed:", e, flush=True)
    if data is None:
        sys.exit("all sources failed")

    n = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            base = os.path.basename(m.name)
            if not base.lower().endswith((".jpg", ".jpeg", ".png", ".csv")):
                continue
            dest = os.path.join(RAW, base.replace(" ", "_"))
            with open(dest, "wb") as f:
                f.write(tf.extractfile(m).read())
            n += 1
    print(f"extracted {n} files to {RAW}", flush=True)

if __name__ == "__main__":
    main()
