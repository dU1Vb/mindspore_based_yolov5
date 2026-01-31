#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成与训练相同结构的少量测试数据：images/val + labels/val，用于测试 val 功能。"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = ROOT / "data" / "test_val"
IMG_DIR = TEST_DIR / "images" / "val"
LBL_DIR = TEST_DIR / "labels" / "val"

IMG_W, IMG_H = 640, 480


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    LBL_DIR.mkdir(parents=True, exist_ok=True)

    # 5 张图：2 张用仓库里的图（若有），其余用简单生成的图
    existing = list((ROOT / "data" / "images").glob("*.jpg"))
    for i, p in enumerate(existing[:2]):
        try:
            im = np.array(Image.open(str(p)).convert("RGB"))
            im = np.ascontiguousarray(im)
            h, w = im.shape[:2]
            if (w, h) != (IMG_W, IMG_H):
                im = np.array(Image.fromarray(im).resize((IMG_W, IMG_H), Image.BILINEAR))
        except Exception:
            im = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8) + (i + 1) * 40
        name = f"test_{i+1}"
        Image.fromarray(im).save(str(IMG_DIR / f"{name}.jpg"), quality=95)
        with open(LBL_DIR / f"{name}.txt", "w") as f:
            f.write("0 0.5 0.5 0.3 0.4\n")
            if i == 0:
                f.write("2 0.25 0.3 0.2 0.25\n")

    for i in range(2, 5):
        im = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        im[:] = (80 + i * 30, 60, 120)
        im[100:250, 100:300, :] = [0, 200, 0]
        name = f"test_{i+1}"
        Image.fromarray(im).save(str(IMG_DIR / f"{name}.jpg"), quality=95)
        xc = (100 + 300) / 2 / IMG_W
        yc = (100 + 250) / 2 / IMG_H
        w = 200 / IMG_W
        h = 150 / IMG_H
        with open(LBL_DIR / f"{name}.txt", "w") as f:
            f.write(f"56 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
        if i == 3:
            with open(LBL_DIR / f"{name}.txt", "a") as f:
                f.write("0 0.7 0.6 0.15 0.2\n")

    n = len(list(IMG_DIR.glob("*.jpg")))
    print(f"[OK] Test data: {IMG_DIR} ({n} images)")
    print(f"     Labels:    {LBL_DIR}")
    print("     Usage:     --data data/test_val.yaml")


if __name__ == "__main__":
    main()
