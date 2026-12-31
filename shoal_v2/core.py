# -*- coding: utf-8 -*-
"""shoal_v2.core —— 基础图像运算：颜色空间、形态学、连通域、直方图阈值。

设计约束：本模块只用 numpy + Pillow，保证在无 GPU / 无第三方库的
办公电脑上可运行（与 v1 一致的部署约束）。scipy/skimage 仅作为可选加速。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

# --------------------------------------------------------------------------
# 颜色空间
# --------------------------------------------------------------------------

def rgb_to_hsv(rgb: np.ndarray):
    """返回 (H[0..360], S[0..1], V[0..255])，浮点。"""
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    v = a.max(axis=2)
    mn = a.min(axis=2)
    d = v - mn
    s = np.zeros_like(v)
    np.divide(d, np.maximum(v, 1.0), out=s, where=v > 0)
    h = np.zeros_like(v)
    # 仅对 d>0 计算色相，避免除零
    mask = d > 0
    rm = r[mask]; gm = g[mask]; bm = b[mask]; dm = d[mask]
    hm = np.empty_like(dm)
    idx = rm >= gm
    hm[idx] = (gm[idx] - bm[idx]) * 60.0 / dm[idx]
    hm[~idx] = (bm[~idx] - rm[~idx]) * 60.0 / dm[~idx] + 360.0
    h[mask] = hm
    return h, s, v


def rgb_to_lab(rgb: np.ndarray):
    """近似 CIELAB（D65，简化的 sRGB→XYZ→Lab），供纹理/差异度量用。"""
    a = rgb.astype(np.float32) / 255.0
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    x = 0.4124 * a[..., 0] + 0.3576 * a[..., 1] + 0.1805 * a[..., 2]
    y = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    z = 0.0193 * a[..., 0] + 0.1192 * a[..., 1] + 0.9505 * a[..., 2]
    xn, yn, zn = 0.95047, 1.0, 1.08883

    def f(t):
        return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)

    fx, fy, fz = f(x / xn), f(y / yn), f(z / zn)
    L = 116.0 * fy - 16.0
    aa = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return L, aa, bb


def visible_indices(rgb: np.ndarray):
    """可见光波段常用指数（无近红外时的替代品）。返回 dict of float arrays。

    - vari  : (G-R)/(G+R-B+eps)    可见光大气阻抗植被指数
    - gli   : (2G-R-B)/(2G+R+B+eps) 绿叶指数
    - xndwi : (G-B)/(G+B+eps)       水体指数（可见光近似 NDWI）
    """
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    eps = 1e-3
    return {
        "vari": (g - r) / (g + r - b + eps),
        "gli": (2 * g - r - b) / (2 * g + r + b + eps),
        "xndwi": (g - b) / (g + b + eps),
        "gr": g - r,
        "br": b - r,
        "br_ratio": b / np.maximum(r, 1.0),
    }


def local_std(v: np.ndarray, radius: int = 3):
    """局部标准差（纹理粗糙度）。纯 numpy 实现。"""
    v = np.asarray(v, np.float32)
    im = Image.fromarray(np.clip(v, 0, 255).astype(np.uint8))
    mean = np.asarray(im.filter(ImageFilter.BoxBlur(radius)), np.float32)
    v2 = np.clip(v * v, 0.0, 65025.0)
    im2 = Image.fromarray((v2 / 255.0).astype(np.uint8))
    msq = np.asarray(im2.filter(ImageFilter.BoxBlur(radius)), np.float32) * 255.0
    return np.sqrt(np.clip(msq - mean * mean, 0.0, None))


# --------------------------------------------------------------------------
# 形态学（PIL 快速实现，与 v1 相同思路）
# --------------------------------------------------------------------------

def _to_mask(m: np.ndarray) -> Image.Image:
    return Image.fromarray((m.astype(np.uint8) * 255), mode="L")


def dilate(m: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return m.copy()
    k = 2 * radius + 1
    return np.asarray(_to_mask(m).filter(ImageFilter.MaxFilter(k))) > 127


def erode(m: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return m.copy()
    k = 2 * radius + 1
    return np.asarray(_to_mask(m).filter(ImageFilter.MinFilter(k))) > 127


def opening(m: np.ndarray, radius: int) -> np.ndarray:
    return dilate(erode(m, radius), radius)


def closing(m: np.ndarray, radius: int) -> np.ndarray:
    return erode(dilate(m, radius), radius)


def distance_transform(m: np.ndarray):
    """欧氏距离变换（到最近 True 像素的距离，单位像素）。

    优先使用 scipy；否则用 PIL 迭代膨胀的整数近似。
    """
    try:
        from scipy import ndimage  # 可选加速
        return ndimage.distance_transform_edt(~m)
    except Exception:
        dist = np.full(m.shape, 1e6, np.float32)
        dist[m] = 0.0
        r = 1
        cur = m
        while cur.any():
            ring = dilate(m, r) & ~cur
            if not ring.any():
                break
            dist[ring] = r
            cur = cur | ring
            r += 1
            if r > 400:
                break
        return dist


# --------------------------------------------------------------------------
# 连通域（行程编码 + 并查集，4 邻接；与 v1 相同实现）
# --------------------------------------------------------------------------

class _UnionFind:
    __slots__ = ("parent", "size")

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        p = self.parent
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def label_components(mask: np.ndarray):
    """4-邻接连通域标记。返回 (labels int32, count)。"""
    h, w = mask.shape
    m8 = mask.astype(np.int8)
    padded = np.zeros((h, w + 2), np.int8)
    padded[:, 1:-1] = m8
    diff = np.diff(padded, axis=1)
    start_pos = np.argwhere(diff == 1)
    end_pos = np.argwhere(diff == -1)
    n_runs = len(start_pos)
    if n_runs == 0:
        return np.zeros((h, w), np.int32), 0
    row_of = start_pos[:, 0]
    col_s = start_pos[:, 1].astype(np.int32)
    col_e = end_pos[:, 1].astype(np.int32)
    uf = _UnionFind(n_runs)
    row_ptr = np.searchsorted(row_of, np.arange(h + 1))
    for y in range(1, h):
        i, i_end = row_ptr[y - 1], row_ptr[y]
        j, j_end = row_ptr[y], row_ptr[y + 1]
        while i < i_end and j < j_end:
            if col_s[i] < col_e[j] and col_s[j] < col_e[i]:
                uf.union(i, j)
            if col_e[i] <= col_e[j]:
                i += 1
            else:
                j += 1
    roots = np.array([uf.find(i) for i in range(n_runs)], dtype=np.int32)
    _, inv = np.unique(roots, return_inverse=True)
    run_labels = (inv + 1).astype(np.int32)
    labels = np.zeros((h, w), np.int32)
    for i in range(n_runs):
        labels[row_of[i], col_s[i]:col_e[i]] = run_labels[i]
    return labels, int(run_labels.max())


def component_stats(labels: np.ndarray, count: int, weights: dict):
    """对每个连通域聚合统计。

    weights: {name: array}。返回 {name: np.array[count+1]}，
    其中 0 号是背景。area 恒有。
    """
    flat = labels.ravel()
    out = {}
    for name, w in weights.items():
        out[name] = np.bincount(flat, weights=w.ravel().astype(np.float64),
                                minlength=count + 1)
    out["area"] = np.bincount(flat, minlength=count + 1).astype(np.float64)
    return out


def mask_at(labels: np.ndarray, i: int) -> np.ndarray:
    return labels == i


def largest_components(mask: np.ndarray, k: int = 1):
    """保留面积最大的 k 个连通域。返回新掩膜。"""
    lab, n = label_components(mask)
    if n == 0:
        return np.zeros_like(mask)
    areas = np.bincount(lab.ravel(), minlength=n + 1)
    order = np.argsort(areas[1:])[::-1][:k] + 1
    keep = np.zeros(n + 1, bool)
    keep[order] = True
    return keep[lab]


# --------------------------------------------------------------------------
# 直方图阈值
# --------------------------------------------------------------------------

def otsu1(values: np.ndarray, nbins: int = 256, rng=(0.0, 255.0)):
    """单阈值 Otsu。"""
    values = np.asarray(values, np.float32)
    hist, edges = np.histogram(values, bins=nbins, range=rng)
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) * 0.5
    P = np.cumsum(hist)
    M = np.cumsum(hist * centers)
    total, mean_t = P[-1], M[-1]
    if total <= 0:
        return float(rng[0])
    var_b = np.zeros(nbins)
    valid = (P > 0) & (total - P > 0)
    var_b[valid] = (mean_t * P[valid] - M[valid]) ** 2 / (P[valid] * (total - P[valid]))
    i = int(np.argmax(var_b))
    return float(centers[i])


def otsu3(values: np.ndarray, nbins: int = 128):
    """三分类 Otsu，返回 (t1, t2)。"""
    values = np.asarray(values, np.float32)
    if values.size == 0:
        return 0.0, 255.0
    hist, edges = np.histogram(values, bins=nbins, range=(0.0, 255.0))
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) * 0.5
    P = np.cumsum(hist)
    M = np.cumsum(hist * centers)
    total, mean_t = P[-1], M[-1]
    if total <= 0:
        return 0.0, 255.0
    best_var, best = -1.0, None
    for i in range(1, nbins - 2):
        wi = P[i]
        if wi <= 0:
            continue
        mi = M[i] / wi
        for j in range(i + 1, nbins - 1):
            wj = P[j] - P[i]
            wk = total - P[j]
            if wj <= 0 or wk <= 0:
                continue
            mj = (M[j] - M[i]) / wj
            mk = (mean_t - M[j]) / wk
            var = wi * (mi - mean_t) ** 2 + wj * (mj - mean_t) ** 2 + wk * (mk - mean_t) ** 2
            if var > best_var:
                best_var = var
                best = (centers[i], centers[j])
    if best is None:
        return 0.0, 255.0
    return float(best[0]), float(best[1])


def blur(m: np.ndarray, sigma: float) -> np.ndarray:
    """高斯模糊。输入可为 0~255 或 0~1 浮点，返回同尺度浮点。"""
    a = np.asarray(m, np.float32)
    if a.size and a.max() <= 1.0 + 1e-6:
        u = np.clip(a, 0.0, 1.0)
        im = Image.fromarray((u * 255.0).astype(np.uint8))
        return np.asarray(im.filter(ImageFilter.GaussianBlur(sigma)), np.float32) / 255.0
    im = Image.fromarray(np.clip(a, 0.0, 255.0).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(sigma)), np.float32)
