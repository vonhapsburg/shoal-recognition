# -*- coding: utf-8 -*-
"""shoal_v2.candidates —— 三类候选提取：闭合块（心滩）、亮沙区（边滩）、植被滩。"""
from __future__ import annotations

import numpy as np

from . import core as C


def _surround_ratio(comp: np.ndarray, water: np.ndarray, reach: int = 2):
    """区域被水体包围程度：区域内边界像素中，reach 像素内有水的占比。"""
    edge = comp & ~C.erode(comp, 1)
    if not edge.any():
        return 0.0
    near_water = C.dilate(water, reach)
    return float((edge & near_water).sum()) / float(edge.sum())


def candidate_holes(dark_water: np.ndarray, water: np.ndarray, v_s: np.ndarray,
                    gli: np.ndarray, corridor: np.ndarray, p, h: int, w: int):
    """候选 A：闭合块（被暗水包围的非水区域，心滩/江心洲）。

    基准与 v1 相同：对"非暗水"做连通域，取被水环绕的闭合块。
    对 v1 的放宽：允许少量接触图像边框（被裁剪的心滩），用
    水环绕率 + 走廊内占比双重约束防止大片陆地混入。
    """
    min_area = max(p.min_area, p.min_area_ratio * h * w)
    max_area = p.max_area_ratio * h * w

    lab, n = C.label_components(~dark_water)  # 非暗水区域
    if n == 0:
        return np.zeros_like(dark_water), {}
    flat = lab.ravel()
    stats = C.component_stats(lab, n, {"sum_v": v_s, "sum_gli": gli})
    areas = stats["area"]
    mean_v = stats["sum_v"] / np.maximum(areas, 1)
    mean_gli = stats["sum_gli"] / np.maximum(areas, 1)

    corr_soft = C.dilate(corridor, 3)   # 略微放宽走廊边界
    keep = np.zeros(n + 1, bool)
    info = {}
    for i in range(1, n + 1):
        if not (min_area <= areas[i] <= max_area):
            continue
        comp = lab == i
        # 走廊内占比：闭合块主体必须在河道走廊内
        if float((comp & corr_soft).sum()) / areas[i] < p.hole_corridor_frac:
            continue
        sr = _surround_ratio(comp, water, p.surround_reach)
        # 心滩：水环绕率高，且整体亮度高于水体（含植被滩：GLI 高也行）
        is_bright = mean_v[i] >= p.t_water + p.hole_margin
        is_veg = mean_gli[i] >= p.gli_min
        if sr >= p.surround_min and (is_bright or is_veg):
            keep[i] = True
            info[i] = dict(surround=sr, mean_v=float(mean_v[i]),
                           mean_gli=float(mean_gli[i]), kind="closed")
    holes = keep[lab]
    return holes, info


def candidate_sand(v_s: np.ndarray, sat: np.ndarray, corridor: np.ndarray,
                   dark_water: np.ndarray, p, h: int, w: int):
    """候选 B：亮沙区（走廊内亮而低饱和，边滩/岸滩）。

    沙亮度阈值：全局三分类 Otsu 上阈值 t2 与"水体阈值+边距"取较大。
    （v1 经验 + 修正：不再用走廊内 Otsu，它会被走廊中占多数的沙体
    自身把阈值顶到 240+，导致整图漏检。）
    """
    t_sand = float(max(p.t2_global, p.t_water + p.sand_margin))
    t_sand = float(np.clip(t_sand, 110.0, 225.0))

    sand = (v_s >= t_sand) & (sat <= p.sat_max) & corridor & ~dark_water
    sand = C.opening(sand, p.open_radius)
    sand = C.closing(sand, p.close_radius)
    return sand, dict(t_sand=t_sand)


def candidate_veg(corridor: np.ndarray, water: np.ndarray, gli: np.ndarray,
                  v_s: np.ndarray, p, h: int, w: int):
    """候选 C：植被滩（江心洲/边滩的植被覆盖部分）。

    v1 的局限之一：植被滩漏检。思路：走廊内 GLI 高（植被）且被水环绕
    的闭合块，亮度中等（非阴影）。以"走廊内 + 植被 + 邻水"闭合取。
    """
    min_area = max(p.min_area, p.min_area_ratio * h * w)
    max_area = p.max_area_ratio * h * w
    veg_mask = (gli >= p.gli_min) & corridor & (v_s < p.veg_v_max)
    veg_mask = C.closing(C.opening(veg_mask, 2), 3)

    lab, n = C.label_components(veg_mask)
    if n == 0:
        return np.zeros_like(water), {}
    stats = C.component_stats(lab, n, {})
    keep = np.zeros(n + 1, bool)
    info = {}
    for i in range(1, n + 1):
        if not (min_area <= stats["area"][i] <= max_area):
            continue
        comp = lab == i
        sr = _surround_ratio(comp, water, p.surround_reach)
        if sr >= p.veg_surround_min:
            keep[i] = True
            info[i] = dict(surround=sr, kind="veg")
    return keep[lab], info


def candidates_merge(holes: np.ndarray, sand: np.ndarray, p) -> np.ndarray:
    """候选合并。

    v2 改进：闭运算粘合只对"亮沙"单独做（v1 对并集做，会把巨大闭合块
    与相邻滩粘成超过面积上限的团块而被整体丢弃）。闭合块与亮沙取并集后
    仅做 r=1 开运算去噪，不再跨来源粘合。
    """
    sand_m = C.closing(sand, max(2, int(p.merge_radius))) if sand.any() else sand
    cand = holes | sand_m
    if not cand.any():
        return cand
    cand = C.opening(cand, 1)
    return cand
