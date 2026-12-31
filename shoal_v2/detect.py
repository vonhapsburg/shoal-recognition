# -*- coding: utf-8 -*-
"""shoal_v2.detect —— 洲滩检测主流程。

管线（对 v1 五步流程的全面升级）：

  Step 0  预处理：HSV / Lab / 可见光指数 / 纹理
  Step 1  水体识别：多线索投票 + 自适应融合（water.py）
  Step 2  河道走廊：距离变换 + 河宽自适应（corridor.py）
  Step 3  三类候选：闭合块（心滩）+ 亮沙区（边滩）+ 植被滩（candidates.py）
  Step 4  约束过滤：面积 / 邻水率 / 环水率 / 形状（升级版三联约束）
  Step 5  边界精化：局部再分类窄带（refine.py）
  Step 6  统计 + 矢量化 + 面积换算（vector.py）

每张影像的自适应参数（阈值、半径、评分）全部记录在 result['params']，
支持 --debug 逐面板诊断。
"""
from __future__ import annotations

import dataclasses
import numpy as np

from . import core as C
from . import water as W
from . import corridor as CO
from . import candidates as CA
from . import refine as RF


@dataclasses.dataclass
class Params:
    # ---- 水体 ----
    blur_sigma: float = 1.0
    t_dark_clip: tuple = (30.0, 175.0)
    tex_radius: int = 3
    min_river_ratio: float = 0.0008
    water_open_r: int = 1
    water_close_r: int = 1

    # ---- 走廊 ----
    corridor_ratio: float = 0.055
    corridor_mode: str = "short_side"   # 'short_side' | 'river_width'
    corridor_open_r: int = 1
    river_k: int = 3                    # 保留的最大水体个数

    # ---- 候选 ----
    min_area: int = 120
    min_area_ratio: float = 0.0005
    max_area_ratio: float = 0.45
    hole_margin: float = 12.0
    surround_reach: int = 2
    surround_min: float = 0.70          # 闭合块水环绕率下限
    hole_corridor_frac: float = 0.5     # 闭合块在走廊内的占比下限
    gli_min: float = 0.03               # 植被指数下限
    veg_v_max: float = 210.0
    veg_surround_min: float = 0.35
    sat_max: float = 0.34
    sand_margin: float = 22.0
    open_radius: int = 2
    close_radius: int = 2
    merge_radius: int = 3

    # ---- 过滤 ----
    near_dist: int = 12
    near_frac: float = 0.05
    ring_dist: int = 6
    min_ring_water: float = 0.20
    edge_ring_water: float = 0.10       # 触边滩的放宽环水率
    min_fill: float = 0.15              # bbox 填充率下限（形状约束，放宽于 v2 早期 0.30）
    max_aspect: float = 12.0

    # ---- 精化 ----
    refine_band: int = 2
    do_refine: bool = True

    # ---- 光谱验证（最终把关：检出必须真的"像沙"；参数由 707 正 × 426 负
    #      帕累托前沿选定：99% 召回点）----
    verify_spectral: bool = True
    spec_s_max: float = 0.24            # 滩平均饱和度上限
    spec_v_margin: float = 10.0         # 滩平均亮度 ≥ t_sand - margin
    spec_ring: float = 0.35             # 非触边滩环水率下限
    spec_edge_ring: float = 0.05        # 触边滩放宽环水率
    spec_ring_high: float = 0.35        # 环水率≥此值可豁免亮度约束（湿沙岛）

    # ---- 矢量化 ----
    simplify_eps: float = 1.0
    zoom: int = 16                      # 影像来源缩放级别（Google Earth）
    lat_ref: float = 29.3
    image_west: float = None            # 图像左上角经度（可选）
    image_north: float = None           # 图像左上角纬度（可选）

    # ---- 标注/输出 ----
    fill_color: str = "255,215,0"
    edge_color: str = "255,30,30"
    fill_alpha: float = 0.18
    edge_width: float = 2
    label_ids: bool = True
    save_mask: bool = False
    save_vector: bool = False
    debug: bool = False


def detect(rgb: np.ndarray, p: Params) -> dict:
    h, w = rgb.shape[:2]
    H, S, V = C.rgb_to_hsv(rgb)
    idx = C.visible_indices(rgb)
    v_s = C.blur(V, p.blur_sigma)

    # ---- 沙阈值估计（全局三分类 Otsu：暗/中/亮）----
    t1, t2 = C.otsu3(v_s)
    t_water = float(np.clip(t1, 30.0, 175.0))
    p2 = dataclasses.replace(p)
    p2.t_water = t_water
    p2.t1 = t1
    p2.t2_global = t2

    # ---- Step 1 水体 ----
    wres = W.water_detect(rgb, p2)
    water, dark_water = wres["water"], wres["dark_water"]

    # ---- Step 2 走廊 ----
    cres = CO.corridor_build(water, p2, h, w)
    corridor = cres["corridor"]

    # ---- Step 3 候选 ----
    holes, hole_info = CA.candidate_holes(dark_water, water, v_s, idx["gli"],
                                          corridor, p2, h, w)
    sand, sand_info = CA.candidate_sand(v_s, S, corridor, dark_water, p2, h, w)
    p2.t_sand = sand_info["t_sand"]
    veg, veg_info = CA.candidate_veg(corridor, water, idx["gli"], v_s, p2, h, w)
    cand = CA.candidates_merge(holes, sand, p2)

    # ---- Step 4 约束过滤 ----
    labels0, n0 = C.label_components(cand)
    labels, n, finfo = _filter(labels0, n0, water, v_s, S, p2, h, w,
                               hole_info, veg_info)

    # ---- Step 5 边界精化（精化后重新编号并复筛）----
    if p2.do_refine and n > 0:
        labels_r = RF.refine_all(rgb, labels, n, v_s, S, p2)
        labels_r, n_r = C.label_components(labels_r > 0)
        labels, n, finfo = _filter(labels_r, n_r, water, v_s, S, p2, h, w,
                                   hole_info, veg_info)

    # ---- Step 6 统计 + 光谱验证 ----
    final_stats = _final_stats(labels, n, v_s, S, water, p2, h, w)
    stats_pre = final_stats
    if p2.verify_spectral and final_stats:
        labels, n, final_stats = _spectral_verify(
            labels, final_stats, v_s, S, water, p2, h, w)

    params_out = {
        **wres["params"], **cres["params"], **sand_info,
        "t_water": t_water, "t1": float(t1), "t2": float(t2),
        "holes_count": int(holes.any()), "sand_count": int(sand.any()),
        "veg_count": int(veg.any()),
    }
    return dict(
        labels=labels, count=n, stats=final_stats, stats_pre=stats_pre,
        water=water, dark_water=dark_water, corridor=corridor,
        water_score=wres["score"],
        holes=holes, sand=sand, veg=veg, cand=cand,
        v_s=v_s, sat=S, hue=H,
        params=params_out,
    )


def _filter(labels, n, water, v_s, S, p, h, w, hole_info, veg_info):
    """升级版三联约束：面积 / 邻水率 / 环水率 / 形状。

    返回 (重编号 labels, 新 count, info)。
    """
    if n == 0:
        return labels, 0, {}
    min_area = max(p.min_area, p.min_area_ratio * h * w)
    max_area = p.max_area_ratio * h * w
    flat = labels.ravel()
    areas = np.bincount(flat, minlength=n + 1).astype(np.float64)

    water_near = C.dilate(water, max(2, p.near_dist))
    near = np.bincount(flat, weights=water_near.ravel().astype(np.float64),
                       minlength=n + 1)

    keep = np.zeros(n + 1, bool)
    info = {}
    for i in range(1, n + 1):
        area = areas[i]
        if not (min_area <= area <= max_area):
            continue
        if near[i] / area < p.near_frac:
            continue
        comp = labels == i
        ys, xs = np.nonzero(comp)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())

        # 环水率（外接框扩张环带内水体占比）
        rd = max(3, p.ring_dist)
        Y0, Y1 = max(0, y0 - rd), min(h, y1 + rd + 1)
        X0, X1 = max(0, x0 - rd), min(w, x1 + rd + 1)
        sub = comp[Y0:Y1, X0:X1]
        ring = C.dilate(sub, rd) & ~sub
        ring_water = float((ring & water[Y0:Y1, X0:X1]).sum()) / max(int(ring.sum()), 1)
        touches_border = (x0 == 0 or y0 == 0 or x1 == w - 1 or y1 == h - 1)
        min_rw = p.edge_ring_water if touches_border else p.min_ring_water
        if ring_water < min_rw:
            continue

        # 形状约束：bbox 填充率 + 长宽比（滤掉沿河长条亮线）
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        fill = area / max(bw * bh, 1)
        if fill < p.min_fill:
            continue
        if max(bw, bh) / max(min(bw, bh), 1) > p.max_aspect and fill < 0.5:
            continue

        keep[i] = True
        info[i] = dict(ring_water=ring_water, fill=float(fill))

    out = np.zeros_like(labels)
    new_id = 1
    keep_map = {}
    for i in range(1, n + 1):
        if keep[i]:
            out[labels == i] = new_id
            keep_map[i] = new_id
            new_id += 1
    return out, new_id - 1, dict(keep=keep_map, info=info)


def _spectral_verify(labels, stats, v_s, S, water, p, h, w):
    """光谱验证：检出滩的平均光谱必须"像沙"（相对逐图自适应 t_sand）。

    三个门（在 707 正样本 × 426 负样本的帕累托前沿上选定 99% 召回点）：
      mean_s ≤ spec_s_max
      mean_v ≥ t_sand - spec_v_margin，或 环水率 ≥ spec_ring_high（湿沙岛豁免）
      ring_water ≥ spec_ring（触边滩放宽 spec_edge_ring）
    """
    t_sand = p.t_sand
    keep_ids = set()
    for st in stats:
        i = st["id"]
        if st["mean_s"] > p.spec_s_max:
            continue
        if st["mean_v"] < t_sand - p.spec_v_margin \
                and st["ring_water"] < p.spec_ring_high:
            continue
        touches = (st["x0"] == 0 or st["y0"] == 0
                   or st["x1"] == w - 1 or st["y1"] == h - 1)
        need = p.spec_edge_ring if touches else p.spec_ring
        if st["ring_water"] < need:
            continue
        keep_ids.add(i)
    out = np.zeros_like(labels)
    new_stats = []
    new_id = 1
    for st in stats:
        if st["id"] in keep_ids:
            out[labels == st["id"]] = new_id
            ns = dict(st)
            ns["id"] = new_id
            new_stats.append(ns)
            new_id += 1
    return out, new_id - 1, new_stats


def _final_stats(labels, n, v_s, S, water, p, h, w):
    """逐滩统计（重编号后的 labels）。"""
    if n == 0:
        return []
    flat = labels.ravel()
    areas = np.bincount(flat, minlength=n + 1).astype(np.float64)
    sum_v = np.bincount(flat, weights=v_s.ravel(), minlength=n + 1)
    sum_s = np.bincount(flat, weights=S.ravel(), minlength=n + 1)
    yy, xx = np.indices((h, w), sparse=True)
    yy = np.broadcast_to(yy, (h, w)).ravel()
    xx = np.broadcast_to(xx, (h, w)).ravel()
    sum_y = np.bincount(flat, weights=yy.astype(np.float64), minlength=n + 1)
    sum_x = np.bincount(flat, weights=xx.astype(np.float64), minlength=n + 1)

    stats = []
    for i in range(1, n + 1):
        comp = labels == i
        ys, xs = np.nonzero(comp)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        rd = max(3, p.ring_dist)
        Y0, Y1 = max(0, y0 - rd), min(h, y1 + rd + 1)
        X0, X1 = max(0, x0 - rd), min(w, x1 + rd + 1)
        sub = comp[Y0:Y1, X0:X1]
        ring = C.dilate(sub, rd) & ~sub
        ring_water = float((ring & water[Y0:Y1, X0:X1]).sum()) / max(int(ring.sum()), 1)
        stats.append(dict(
            id=i,
            area=int(areas[i]),
            area_ratio=float(areas[i] / (h * w)),
            cx=float(sum_x[i] / areas[i]),
            cy=float(sum_y[i] / areas[i]),
            x0=x0, y0=y0, x1=x1, y1=y1,
            mean_v=float(sum_v[i] / areas[i]),
            mean_s=float(sum_s[i] / areas[i]),
            ring_water=round(ring_water, 3),
            bbox_w=x1 - x0 + 1, bbox_h=y1 - y0 + 1,
        ))
    return stats
