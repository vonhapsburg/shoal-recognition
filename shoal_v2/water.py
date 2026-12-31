# -*- coding: utf-8 -*-
"""shoal_v2.water —— 多线索水体识别（v2 修正版）。

雅江水体特点：河水常为高含沙浊水——亮度中等偏高（V≈150）、低饱和、
色相偏青绿或土黄，与"暗水"假设相去甚远；单类 Otsu 在"沙占多数"的
影像上会把阈值顶到 240+，完全失效。

因此水体阈值采用**三分类 Otsu 的暗/中分界 t1**（对 水体/地表/亮沙
三级直方图稳健），并夹紧在 [t_dark_clip]。

三条线索（投票取并集）：
  1. 暗水   ：V < t1 且色相不偏红（v1 已验证）
  2. 清水   ：绿蓝通道优势（v1 已验证）
  3. 浊水   ：低饱和 + 中高亮度 + 纹理平滑，且**邻接已确认水体**
             （锚定生长，防止把岸上裸地吞进来）
"""
from __future__ import annotations

import numpy as np

from . import core as C


def water_detect(rgb: np.ndarray, p) -> dict:
    """返回 dict(water, dark_water, score, t_dark, params)。

    p 需要字段：blur_sigma, t_dark_clip=(lo,hi), tex_radius,
    min_river_ratio, water_open_r, water_close_r, t1（三分类 Otsu 暗/中分界）
    """
    h, w = rgb.shape[:2]
    H, S, V = C.rgb_to_hsv(rgb)
    idx = C.visible_indices(rgb)

    v_s = C.blur(V, p.blur_sigma)  # 抑制传感器噪点

    # ---- 水体阈值：三分类 Otsu 的暗/中分界 t1（由主流程注入）----
    lo, hi = p.t_dark_clip
    t_dark = float(np.clip(p.t1, lo, hi))

    # ---- 线索 1：暗水（色相不偏红，排除褐色阴影/湿土；约束与 v1 一致，
    #      在 707 样本上调优过：B−R≥−30 比 B/R≥0.75 更能切碎河间滩地）----
    c_dark = (v_s < t_dark) & (idx["gr"] >= -8.0) & (idx["br"] >= -30.0)

    # ---- 线索 2：清水/浅水（绿蓝优势）----
    c_clear = (idx["gr"] > 8.0) & (idx["br_ratio"] > 0.82) & (v_s < 235.0)

    # ---- 线索 3：浊水（泥沙水）----
    # 低饱和 + 中高亮度 + 纹理平滑 的候选，必须以已确认水体为锚生长
    tex = C.local_std(v_s, p.tex_radius)
    t_tex = C.otsu1(tex[::4, ::4], nbins=256,
                    rng=(0.0, float(np.percentile(tex, 99.5))))
    base = c_dark | c_clear
    base = C.closing(C.opening(base, 1), 1)
    c_turbid = ((S < 0.28) & (v_s > t_dark) & (v_s < 205.0)
                & (tex < t_tex * 1.10))
    anchor = C.dilate(base, max(4, p.tex_radius * 2))
    c_turbid = c_turbid & anchor

    # ---- 投票取并集 ----
    water = c_dark | c_clear | c_turbid

    # 形态学开闭
    water = C.closing(C.opening(water, p.water_open_r), p.water_close_r)

    # 只保留大水体（河流/湖泊），滤掉小水塘噪点
    lab, n = C.label_components(water)
    if n > 0:
        areas = np.bincount(lab.ravel(), minlength=n + 1)
        min_river = max(120.0, p.min_river_ratio * h * w)
        keep = areas >= min_river
        keep[0] = False
        water = keep[lab]
    else:
        water = np.zeros((h, w), bool)

    # dark_water：可靠的暗水体（闭合块判定用），约束与 v1 一致
    dark_water = (v_s < t_dark) & (idx["gr"] >= -8.0) & (idx["br"] >= -30.0)
    dark_water = C.closing(C.opening(dark_water, 1), 1)

    # 得分图（诊断/可视化用）：归一化线索计数
    score = (0.5 * c_dark.astype(np.float32) + 0.35 * c_clear.astype(np.float32)
             + 0.3 * c_turbid.astype(np.float32))

    return dict(
        water=water, dark_water=dark_water, score=score,
        t_dark=t_dark, tex=tex, t_tex=t_tex,
        params=dict(t_dark=t_dark, t_tex=float(t_tex)),
    )
