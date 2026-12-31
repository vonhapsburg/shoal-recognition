# -*- coding: utf-8 -*-
"""train_unet.py —— 洲滩语义分割 U-Net 训练脚本（第二阶段，需要 torch 环境）。

环境：pip install torch torchvision segmentation-models-pytorch albumentations

用法：
  python train_unet.py --data <dl_prep_labels.py 的输出目录> --epochs 80 --bs 8

要点：
  - 输入 RGB + 3 个指数通道（VARI / GLI / 伪NDWI 拼接成 6 通道）或仅 RGB（--no-index）
  - 损失 Dice + BCE（二分类）；类别可扩展为 滩/水/其他（--n-class 3 时用 CE+Dice）
  - 预测时把 v2 的"走廊先验"作为后处理掩膜：滩概率 × 走廊 再阈值
"""
import argparse, glob, json, os, random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from torch.utils.data import Dataset, DataLoader


def indices_from_rgb(rgb: np.ndarray):
    a = rgb.astype(np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    eps = 1e-3
    vari = (g - r) / (g + r - b + eps)
    gli = (2 * g - r - b) / (2 * g + r + b + eps)
    ndwi = (g - b) / (g + b + eps)
    return np.stack([vari, gli, ndwi], axis=-1)


class ShoalDataset(Dataset):
    def __init__(self, root, part, with_index=True, n_class=2):
        self.ims = sorted(glob.glob(os.path.join(root, "images", part, "*.png")))
        self.root = root
        self.with_index = with_index
        self.n_class = n_class

    def __len__(self):
        return len(self.ims)

    def __getitem__(self, i):
        img = np.asarray(Image.open(self.ims[i]).convert("RGB"), np.float32) / 255.0
        msk_path = self.ims[i].replace(os.sep + "images" + os.sep, os.sep + "masks" + os.sep)
        msk = np.asarray(Image.open(msk_path), np.float32) / 255.0
        if self.with_index:
            img = np.concatenate([img, indices_from_rgb((img * 255).astype(np.uint8))], axis=-1)
        img = torch.from_numpy(img.transpose(2, 0, 1)).float()
        msk = torch.from_numpy(msk).unsqueeze(0).float()
        return img, msk


class UNet(nn.Module):
    """轻量 U-Net（16 通道起步）。"""
    def __init__(self, in_ch=6, out_ch=1):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1),
                                 nn.BatchNorm2d(o), nn.ReLU(True))
        self.e1 = block(in_ch, 16); self.e2 = block(16, 32); self.e3 = block(32, 64)
        self.e4 = block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.d4 = block(128, 64); self.d3 = block(128, 32); self.d2 = block(64, 16)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.out = nn.Conv2d(16, out_ch, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        d4 = self.d4(self.up(e4)); d3 = self.d3(self.up(torch.cat([d4, e3], 1)))
        d2 = self.d2(self.up(torch.cat([d3, e2], 1)))
        return self.out(torch.cat([self.up(d2), e1], 1))


def dice_loss(pred, target, eps=1.0):
    pred = torch.sigmoid(pred)
    inter = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-index", action="store_true")
    ap.add_argument("--out", default="shoal_unet.pt")
    args = ap.parse_args()

    ds_tr = ShoalDataset(args.data, "train", not args.no_index)
    ds_va = ShoalDataset(args.data, "val", not args.no_index)
    dl_tr = DataLoader(ds_tr, args.bs, shuffle=True, num_workers=2)
    dl_va = DataLoader(ds_va, args.bs, num_workers=2)

    in_ch = 3 if args.no_index else 6
    model = UNet(in_ch=in_ch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = 1e9
    for ep in range(args.epochs):
        model.train()
        for x, y in dl_tr:
            opt.zero_grad()
            p = model(x)
            loss = F.binary_cross_entropy_with_logits(p, y) + dice_loss(p, y)
            loss.backward()
            opt.step()
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for x, y in dl_va:
                tot += dice_loss(model(x), y).item() * len(x)
        v = tot / len(ds_va)
        print(f"epoch {ep+1}/{args.epochs} val dice-loss {v:.4f}")
        if v < best:
            best = v
            torch.save(model.state_dict(), args.out)
    print("best val dice-loss:", best, "->", args.out)


if __name__ == "__main__":
    main()
