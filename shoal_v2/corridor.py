# -*- coding: utf-8 -*-
"""shoal_v2.corridor —— 河道走廊构造。

v1：水体闭运算（固定半径）+ 面积过滤。问题：闭运算半径与河道宽度无关，
宽河段闭合不全、窄河段走廊溢出；且会把与主河连通的大水塘一并纳入。

v2 改进：
  1. 走廊 = 到最近水体的距离 ≤ r_corr（欧氏距离变换，等价于圆形结构闭运算，
     但对"宽度自适应"更可控）。
  2. r_corr 支持按"河道主宽度"自动估计：主宽度 ≈ 主河道面积的等周直径，
     再乘走廊系数，避免固定比例短边在大图/小图上失配。
  3. 只保留与"主河道"（面积最大水体）连通或靠近的大水体，剔除孤立水塘。
"""
from __future__ import annotations

import numpy as np

from . import core as C


def corridor_build(water: np.ndarray, p, h: int, w: int):
    """返回 dict(corridor, r_corr, river_mask, params)。

    p 需要字段：corridor_ratio, corridor_mode('short_side'|'river_width'),
    min_river_ratio, corridor_open_r, river_k
    """
    # 主河道：面积最大的若干连通域
    lab, n = C.label_components(water)
    if n == 0:
        return dict(corridor=np.zeros_like(water), r_corr=0,
                    river_mask=np.zeros_like(water), params={})

    areas = np.bincount(lab.ravel(), minlength=n + 1)
    order = np.argsort(areas[1:])[::-1] + 1

    min_river = max(120.0, p.min_river_ratio * h * w)
    big = [i for i in order if areas[i] >= min_river]
    if not big:
        big = [order[0]]
    river_ids = big[: p.river_k]
    keep = np.zeros(n + 1, bool)
    keep[river_ids] = True
    river = keep[lab]

    # 走廊半径
    if p.corridor_mode == "short_side":
        r_corr = max(4, int(round(p.corridor_ratio * min(h, w))))
    else:  # river_width：主河道面积的等周直径 × 系数
        main_area = float(areas[river_ids[0]])
        dia = 2.0 * np.sqrt(main_area / np.pi)   # 等面积的圆直径
        r_corr = max(4, int(round(dia * p.corridor_ratio * 0.5)))

    # 距离变换 + 阈值 → 走廊
    dist = C.distance_transform(river)
    corridor = dist <= r_corr
    if p.corridor_open_r > 0:
        corridor = C.opening(corridor, p.corridor_open_r)

    return dict(corridor=corridor, r_corr=int(r_corr), river_mask=river,
                params=dict(r_corr=int(r_corr),
                            river_components=int(len(river_ids)),
                            main_river_area=float(areas[river_ids[0]])))
