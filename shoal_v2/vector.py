# -*- coding: utf-8 -*-
"""shoal_v2.vector —— 掩膜矢量化与面积换算（补上 v1 缺失的业务环节）。

输出 GeoJSON（图像像素坐标 + 可选经纬度），并计算物理面积（m²）：

  GSD = 156543.03392 * cos(lat) / 2^zoom  （Web Mercator 名义分辨率）
  面积_m² = 面积_px * GSD²

轮廓提取：优先 skimage.find_contours；否则内置 marching squares。
多边形简化：Douglas-Peucker。
"""
from __future__ import annotations

import json
import math

import numpy as np

from . import core as C


# --------------------------------------------------------------------------
# marching squares（内置，无依赖）
# --------------------------------------------------------------------------

def _interp(p1, p2, v1, v2, level):
    t = (level - v1) / (v2 - v1) if abs(v2 - v1) > 1e-12 else 0.0
    return p1 + t * (p2 - p1)


def marching_squares(mask: np.ndarray, level: float = 0.5):
    """二值掩膜 → 闭合轮廓列表（y,x 坐标，浮点）。

    简化实现：对每个 2x2 单元做线性插值，返回 polyline 段，
    再按端点拼接成环。
    """
    h, w = mask.shape
    f = mask.astype(np.float32)
    segments = {}  # start point -> end point

    def add(a, b):
        a, b = tuple(a), tuple(b)
        segments[a] = b

    for y in range(h - 1):
        for x in range(w - 1):
            v00, v01 = f[y, x], f[y, x + 1]
            v10, v11 = f[y + 1, x], f[y + 1, x + 1]
            idx = (v00 >= level) | ((v01 >= level) << 1) | ((v11 >= level) << 2) | ((v10 >= level) << 3)
            if idx in (0, 15):
                continue
            p_top = _interp(np.array([y, x], np.float64), np.array([y, x + 1], np.float64), v00, v01, level)
            p_right = _interp(np.array([y, x + 1], np.float64), np.array([y + 1, x + 1], np.float64), v01, v11, level)
            p_bottom = _interp(np.array([y + 1, x], np.float64), np.array([y + 1, x + 1], np.float64), v10, v11, level)
            p_left = _interp(np.array([y, x], np.float64), np.array([y + 1, x], np.float64), v00, v10, level)
            # 16 种 case 的线段（saddle 情况 5/10 取一种连线）
            cases = {
                1: [(p_left, p_top)], 2: [(p_top, p_right)], 3: [(p_left, p_right)],
                4: [(p_right, p_bottom)], 5: [(p_left, p_top), (p_right, p_bottom)],
                6: [(p_top, p_bottom)], 7: [(p_left, p_bottom)],
                8: [(p_bottom, p_left)], 9: [(p_top, p_bottom)],
                10: [(p_left, p_bottom), (p_top, p_right)],
                11: [(p_right, p_bottom)], 12: [(p_top, p_left)],
                13: [(p_left, p_right)], 14: [(p_bottom, p_left)],
            }
            for a, b in cases[idx]:
                add(a, b)

    # 拼接线段为环
    rings = []
    while segments:
        start = next(iter(segments))
        ring = [np.array(start)]
        cur = segments.pop(start)
        while True:
            ring.append(cur)
            nxt = segments.pop(tuple(cur), None)
            if nxt is None:
                break
            cur = nxt
        if len(ring) >= 4:
            rings.append(np.stack(ring))
    return rings


# --------------------------------------------------------------------------
# 简化（Douglas-Peucker）
# --------------------------------------------------------------------------

def _dp(points, eps):
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    nrm = np.hypot(ab[0], ab[1])
    if nrm < 1e-9:
        d = np.hypot(points[:, 0] - a[0], points[:, 1] - a[1])
    else:
        d = np.abs((points - a) @ np.array([-ab[1], ab[0]]) / nrm)
    i = int(np.argmax(d))
    if d[i] < eps:
        return np.stack([a, b])
    left = _dp(points[: i + 1], eps)
    right = _dp(points[i:], eps)
    return np.concatenate([left[:-1], right])


def simplify_ring(ring: np.ndarray, eps: float):
    return _dp(ring, eps)


# --------------------------------------------------------------------------
# 输出
# --------------------------------------------------------------------------

def gsd_at(lat_deg: float, zoom: int) -> float:
    """Web Mercator 名义地面分辨率 (m/px)。"""
    return 156543.03392 * math.cos(math.radians(lat_deg)) / (2 ** zoom)


def mask_to_geojson(labels: np.ndarray, count: int, stats: list, p) -> dict:
    """labels + stats(每滩 dict) → GeoJSON FeatureCollection（像素坐标）。

    stats 项至少含：id, area, centroid 等。可选把像素坐标换算为经纬度
    （需要 image 左上角坐标 lat/lon，p.image_west / p.image_north）。
    """
    use_geo = (p.image_west is not None and p.image_north is not None
               and p.zoom is not None)
    gsd = gsd_at(p.lat_ref or 29.3, p.zoom or 16) if (p.zoom is not None) else None

    features = []
    for st in stats:
        i = st["id"]
        comp = labels == i
        if not comp.any():
            continue
        try:
            from skimage import measure  # 可选
            rings = measure.find_contours(comp.astype(float), 0.5)
            rings = [np.fliplr(r) for r in rings]  # (row,col) -> (x,y)
        except Exception:
            rings = marching_squares(comp, 0.5)
        rings = [simplify_ring(r, p.simplify_eps) for r in rings if len(r) >= 4]
        if not rings:
            continue

        polys = []
        for r in rings:
            pts = r[:, [1, 0]].tolist()  # (x, y)
            if use_geo:
                gsd_l = gsd_at(p.image_north - pts[0][1] * gsd / 111320.0,
                               p.zoom) if gsd else gsd
                pts = [[p.image_west + x * gsd_l / 111320.0,
                        p.image_north - y * gsd / 110540.0] for x, y in pts]
            polys.append(pts)

        props = {k: v for k, v in st.items()}
        if gsd is not None:
            props["area_m2"] = round(st["area"] * gsd ** 2, 2)
        features.append(dict(
            type="Feature",
            geometry=dict(type="MultiPolygon" if len(polys) > 1 else "Polygon",
                          coordinates=[polys] if len(polys) > 1 else polys),
            properties=props,
        ))
    return dict(type="FeatureCollection", features=features)
