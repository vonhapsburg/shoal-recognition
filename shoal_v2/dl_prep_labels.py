# -*- coding: utf-8 -*-
"""shoal_v2 伪标签数据准备（深度学习第二阶段的数据管线）。

用法：
  1. 先用 v2 批量生成掩膜：python -m shoal_v2.cli <目录> -o <out> --save-mask
  2. python dl_prep_labels.py --images <目录> --masks <out>/masks --dst <数据集目录>

产物（按 8:1:1 划分）：
  <dst>/images/{train,val,test}/*.png
  <dst>/masks/{train,val,test}/*.png   0=背景 1=洲滩 2=水体（可选）
  <dst>/split.json

说明：v2 掩膜是"弱标签"——边界可能欠 1~2 像素、植被滩只含闭合块轮廓。
建议先人工修正 100~200 张（把掩膜叠在原图上逐张核对）再训练 U-Net。
"""
import argparse, json, os, random, shutil
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="原图目录")
    ap.add_argument("--masks", required=True, help="v2 掩膜目录")
    ap.add_argument("--water-masks", default=None, help="可选：水体掩膜目录")
    ap.add_argument("--dst", required=True, help="数据集输出目录")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tile", type=int, default=256, help="切片大小（0=不切片）")
    ap.add_argument("--stride", type=int, default=192, help="切片步长")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    exts = (".png", ".jpg", ".jpeg", ".bmp")
    names = sorted(f for f in os.listdir(args.images)
                   if f.lower().endswith(exts)
                   and os.path.exists(os.path.join(args.masks, f)))
    rng.shuffle(names)
    n = len(names)
    n_tr, n_va = int(n * 0.8), int(n * 0.1)
    split = {"train": names[:n_tr], "val": names[n_tr:n_tr + n_va],
             "test": names[n_tr + n_va:]}

    for part, fs in split.items():
        for sub in ("images", "masks", "water"):
            os.makedirs(os.path.join(args.dst, sub, part), exist_ok=True)
        for f in fs:
            img = Image.open(os.path.join(args.images, f)).convert("RGB")
            msk = Image.open(os.path.join(args.masks, f)).convert("L")
            wmk = None
            if args.water_masks:
                wp = os.path.join(args.water_masks, f)
                if os.path.exists(wp):
                    wmk = Image.open(wp).convert("L")
            if args.tile <= 0:
                img.save(os.path.join(args.dst, "images", part, f))
                msk.save(os.path.join(args.dst, "masks", part, f))
                if wmk:
                    wmk.save(os.path.join(args.dst, "water", part, f))
                continue
            a = np.asarray(img)
            m = np.asarray(msk)
            w = np.asarray(wmk) if wmk else None
            h, ww = m.shape
            k = 0
            for y in range(0, max(1, h - args.tile + 1), args.stride):
                for x in range(0, max(1, ww - args.tile + 1), args.stride):
                    sub_m = m[y:y + args.tile, x:x + args.tile]
                    if sub_m.sum() < args.tile * args.tile * 0.002:  # 无滩切片跳过(可关)
                        continue
                    stem = f.replace(".", "_") + f"_{k:04d}.png"
                    Image.fromarray(a[y:y + args.tile, x:x + args.tile]).save(
                        os.path.join(args.dst, "images", part, stem))
                    Image.fromarray(sub_m).save(os.path.join(args.dst, "masks", part, stem))
                    if w is not None:
                        Image.fromarray(w[y:y + args.tile, x:x + args.tile]).save(
                            os.path.join(args.dst, "water", part, stem))
                    k += 1
    with open(os.path.join(args.dst, "split.json"), "w", encoding="utf-8") as fh:
        json.dump(split, fh, ensure_ascii=False, indent=1)
    print(f"完成：{n} 张 → {args.dst}")


if __name__ == "__main__":
    main()
