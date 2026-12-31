# -*- coding: utf-8 -*-
"""shoal_v2.refine —— 边界精化。

全局阈值得到的边界往往偏保守/偏冒进：滩内湿润暗斑被漏掉、
滩外亮石被吞进。v2 对每个保留滩做**局部再分类**：

  1. 取滩的外接框扩张 band 像素的小图；
  2. 在该小图内对 (V, S) 联合得分做 2 类 Otsu，得到局部模型；
  3. 只重分类"边界窄带"（当前掩膜边界 ±band 内）像素——既修正边界，
     又不破坏滩体主体；
  4. 与当前掩膜取交/并平滑，保留最大连通体。

默认强度较轻（band=2~3），避免过拟合局部纹理。
"""
from __future__ import annotations

import numpy as np

from . import core as C


def refine_component(rgb: np.ndarray, comp: np.ndarray, v_s: np.ndarray,
                     sat: np.ndarray, p) -> np.ndarray:
    """对单个连通域做边界窄带局部再分类。返回修正后的掩膜。"""
    band = max(1, int(p.refine_band))
    if not comp.any():
        return comp

    ys, xs = np.nonzero(comp)
    y0, y1 = max(0, ys.min() - band - 2), min(rgb.shape[0], ys.max() + band + 3)
    x0, x1 = max(0, xs.min() - band - 2), min(rgb.shape[1], xs.max() + band + 3)
    sub_comp = comp[y0:y1, x0:x1]
    sub_v = v_s[y0:y1, x0:x1]
    sub_s = sat[y0:y1, x0:x1]

    # 局部 2 类模型：在"当前掩膜 + 周围带"的并集上做 Otsu
    roi = C.dilate(sub_comp, band)
    vals = sub_v[roi]
    sats = sub_s[roi]
    if vals.size < 64:
        return comp

    t_v = C.otsu1(vals[::2], nbins=128)
    t_s = C.otsu1(sats[::2], nbins=128, rng=(0.0, 1.0))

    # 沙类得分：亮且低饱和（与全局判据一致，但阈值局部化）
    local_sand = (sub_v >= t_v) & (sub_s <= max(0.15, t_s))
    # 滩内主体保留（不推翻全局判定的主体）
    core = C.erode(sub_comp, band + 1)
    new_comp = (local_sand & roi) | core
    new_comp = C.closing(C.opening(new_comp, 1), 1)

    # 与旧掩膜重叠不足 60% 说明局部模型跑偏，退回原样
    if float((new_comp & sub_comp).sum()) / max(float(sub_comp.sum()), 1.0) < 0.6:
        return comp
    out = comp.copy()
    out[y0:y1, x0:x1] = new_comp
    out = C.largest_components(out, 1)
    return out


def refine_all(rgb: np.ndarray, labels: np.ndarray, count: int,
               v_s: np.ndarray, sat: np.ndarray, p) -> np.ndarray:
    """对每个滩做边界精化，重标号。返回新 labels。"""
    if count == 0:
        return labels
    out = np.zeros_like(labels)
    for i in range(1, count + 1):
        comp = labels == i
        fixed = refine_component(rgb, comp, v_s, sat, p)
        out[fixed] = i
    return out
