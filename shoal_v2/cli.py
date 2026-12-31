# -*- coding: utf-8 -*-
"""shoal_v2.cli —— 命令行入口。

用法：
    python -m shoal_v2.cli 图片/目录 -o 输出目录 [选项]

输出：
    annotated/<name>.png      原图 + 洲滩填充 + 红色轮廓 + 编号
    masks/<name>.png          二值掩膜（白=洲滩）
    vector/<name>.geojson     矢量轮廓（像素坐标；--lon-lat 可转经纬度）
    debug/<name>_debug.png    九联诊断拼图（--debug）
    shoals.csv                逐滩统计（含 area_m2 面积换算）
    params.json               每图自适应参数（诊断用）
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .detect import Params, detect
from . import core as C
from . import vector as V

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _parse_color(text, default):
    try:
        parts = [int(float(x)) for x in text.split(",")]
        if len(parts) == 3:
            return tuple(max(0, min(255, c)) for c in parts)
    except Exception:
        pass
    return default


def _load_font(size: int):
    for path in [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        try:
            if os.path.exists(path):
                return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def annotate(rgb: np.ndarray, result: dict, p) -> Image.Image:
    h, w = rgb.shape[:2]
    out = rgb.astype(np.float32)
    labels = result["labels"]
    mask = labels > 0
    fill_color = np.array(_parse_color(p.fill_color, (255, 215, 0)), np.float32)
    edge_color = np.array(_parse_color(p.edge_color, (255, 30, 30)), np.float32)

    if mask.any() and p.fill_alpha > 0:
        out[mask] = out[mask] * (1.0 - p.fill_alpha) + fill_color * p.fill_alpha
    edge_w = max(1, int(p.edge_width))
    if mask.any():
        edge = mask & ~C.erode(mask, edge_w)
        out[edge] = edge_color

    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
    if p.label_ids and result["stats"]:
        draw = ImageDraw.Draw(img)
        fs = max(12, int(round(0.030 * min(h, w))))
        font = _load_font(fs)
        for st in result["stats"]:
            tx = int(np.clip(st["cx"], 2, w - 2))
            ty = int(np.clip(st["cy"], 2, h - 2))
            draw.text((tx, ty), str(st["id"]), font=font,
                      fill=tuple(int(c) for c in edge_color),
                      anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0))
    return img


def debug_montage(rgb: np.ndarray, result: dict) -> Image.Image:
    h, w = rgb.shape[:2]
    pa = result["params"]

    def tint(mask, color):
        img = rgb.astype(np.float32)
        img[mask] = img[mask] * 0.35 + np.array(color, np.float32) * 0.65
        return img.astype(np.uint8)

    panels = [
        ("original", rgb),
        (f"water t_dark={pa.get('t_dark', 0):.0f}", tint(result["water"], (0, 120, 255))),
        ("water score", tint(result["water_score"] >= 0.5, (0, 200, 200))),
        (f"corridor r={pa.get('r_corr', 0)}", tint(result["corridor"], (0, 255, 120))),
        ("closed islands", tint(result["holes"], (255, 140, 0))),
        (f"bright sand t={pa.get('t_sand', 0):.0f}", tint(result["sand"], (255, 220, 0))),
        ("vegetated", tint(result["veg"], (60, 220, 60))),
        ("final mask", tint(result["labels"] > 0, (255, 40, 40))),
    ]
    tiles = []
    for title, arr in panels:
        im = Image.fromarray(np.asarray(arr))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 220, 18], fill=(0, 0, 0))
        d.text((4, 2), title, fill=(255, 255, 255))
        tiles.append(im)
    ann = annotate(rgb, result, argparse.Namespace(
        fill_color="255,215,0", edge_color="255,30,30",
        fill_alpha=0.22, edge_width=2, label_ids=True))
    tiles.append(ann)

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (w * cols, h * rows + (rows - 1) * 6), (20, 20, 20))
    for i, im in enumerate(tiles):
        canvas.paste(im, ((i % cols) * w, (i // cols) * (h + 6)))
    return canvas


def process_one(path: Path, out_dir: Path, p) -> tuple:
    t0 = time.time()
    rgb = load_rgb(path)
    result = detect(rgb, p)
    stem = path.stem

    (out_dir / "annotated").mkdir(parents=True, exist_ok=True)
    annotate(rgb, result, p).save(out_dir / "annotated" / f"{stem}.png")

    if p.save_mask:
        (out_dir / "masks").mkdir(parents=True, exist_ok=True)
        Image.fromarray((result["labels"] > 0).astype(np.uint8) * 255, mode="L").save(
            out_dir / "masks" / f"{stem}.png")

    if p.save_vector:
        (out_dir / "vector").mkdir(parents=True, exist_ok=True)
        gj = V.mask_to_geojson(result["labels"], result["count"], result["stats"], p)
        with open(out_dir / "vector" / f"{stem}.geojson", "w", encoding="utf-8") as fh:
            json.dump(gj, fh, ensure_ascii=False)

    if p.debug:
        (out_dir / "debug").mkdir(parents=True, exist_ok=True)
        debug_montage(rgb, result).save(out_dir / "debug" / f"{stem}_debug.png")

    gsd = V.gsd_at(p.lat_ref, p.zoom)
    records = []
    for st in result["stats"]:
        records.append(dict(
            image=path.name, shoal_id=st["id"],
            area_px=st["area"], area_ratio=round(st["area_ratio"], 6),
            area_m2=round(st["area"] * gsd ** 2, 1),
            centroid_x=round(st["cx"], 1), centroid_y=round(st["cy"], 1),
            bbox_x0=st["x0"], bbox_y0=st["y0"], bbox_x1=st["x1"], bbox_y1=st["y1"],
            mean_v=round(st["mean_v"], 1), mean_s=round(st["mean_s"], 3),
            ring_water=st["ring_water"],
            width=rgb.shape[1], height=rgb.shape[0],
        ))

    h, w = rgb.shape[:2]
    t_sand = result["params"].get("t_sand", 180.0)
    cand_records = []
    for st in result["stats_pre"]:
        touches = (st["x0"] == 0 or st["y0"] == 0 or st["x1"] == w - 1 or st["y1"] == h - 1)
        cand_records.append(dict(
            image=path.name, cand_id=st["id"],
            area_px=st["area"],
            mean_v=round(st["mean_v"], 1), mean_s=round(st["mean_s"], 3),
            ring_water=st["ring_water"], touches=int(touches),
            t_sand=round(t_sand, 1),
        ))
    return records, result["count"], time.time() - t0, result["params"], cand_records


def _pool_task(task):
    path_str, out_str, params = task
    try:
        recs, n_bars, dt, pa, cands = process_one(Path(path_str), Path(out_str), params)
        return path_str, recs, n_bars, dt, pa, cands, None
    except Exception as e:
        import traceback
        return path_str, [], 0, 0.0, {}, [], f"{type(e).__name__}: {e}"


def _iter_images(src: Path, recursive: bool):
    if src.is_file():
        yield src
        return
    pattern = "**/*" if recursive else "*"
    for f in sorted(src.glob(pattern)):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
            yield f


def build_parser():
    ap = argparse.ArgumentParser(
        description="洲滩识别 v2：多线索水体 + 河宽自适应走廊 + 三类候选 + 边界精化 + 矢量化",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("input", help="输入图像或图像目录")
    ap.add_argument("-o", "--out", default=None, help="输出目录")
    ap.add_argument("--recursive", action="store_true", help="递归遍历子目录")
    ap.add_argument("--workers", type=int, default=1, help="批量进程数")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张")
    ap.add_argument("--quiet", action="store_true", help="只打印汇总")

    g = ap.add_argument_group("识别参数")
    g.add_argument("--sat-max", type=float, default=0.34, help="沙最大饱和度")
    g.add_argument("--sand-margin", type=float, default=22.0, help="沙阈值相对水体阈值最小增量")
    g.add_argument("--corridor-ratio", type=float, default=0.055, help="走廊半径占短边比例")
    g.add_argument("--corridor-mode", choices=["short_side", "river_width"],
                   default="short_side", help="走廊半径估计方式")
    g.add_argument("--min-ring-water", type=float, default=0.20, help="环水率下限")
    g.add_argument("--edge-ring-water", type=float, default=0.10, help="触边滩环水率下限")
    g.add_argument("--surround-min", type=float, default=0.55, help="闭合块水环绕率下限")
    g.add_argument("--gli-min", type=float, default=0.03, help="植被指数下限")
    g.add_argument("--min-area", type=int, default=120, help="最小滩面积(px)")
    g.add_argument("--min-area-ratio", type=float, default=0.0005)
    g.add_argument("--max-area-ratio", type=float, default=0.45)
    g.add_argument("--merge-radius", type=int, default=4, help="碎块粘合半径")
    g.add_argument("--near-dist", type=int, default=12, help="邻水判定距离(px)")
    g.add_argument("--near-frac", type=float, default=0.05, help="邻水率下限")
    g.add_argument("--min-fill", type=float, default=0.15, help="外接框填充率下限")
    g.add_argument("--spec-s-max", type=float, default=0.24, help="光谱验证：滩平均饱和度上限")
    g.add_argument("--spec-v-margin", type=float, default=10.0, help="光谱验证：滩平均亮度距 t_sand 的容差")
    g.add_argument("--spec-ring", type=float, default=0.35, help="光谱验证：环水率下限")
    g.add_argument("--spec-edge-ring", type=float, default=0.05, help="光谱验证：触边滩环水率下限")
    g.add_argument("--no-verify", dest="verify_spectral", action="store_false",
                   help="关闭光谱验证")
    g.set_defaults(verify_spectral=True)
    g.add_argument("--no-refine", dest="do_refine", action="store_false",
                   help="关闭边界精化")
    g.set_defaults(do_refine=True)

    g2 = ap.add_argument_group("矢量化/面积")
    g2.add_argument("--zoom", type=int, default=16, help="影像缩放级别（GSD 换算）")
    g2.add_argument("--lat-ref", type=float, default=29.3, help="参考纬度（GSD 换算）")
    g2.add_argument("--lon-lat", nargs=2, type=float, default=None,
                    metavar=("WEST", "NORTH"), help="图像左上角经纬度（矢量转地理坐标）")

    g3 = ap.add_argument_group("标注参数")
    g3.add_argument("--edge-color", default="255,30,30")
    g3.add_argument("--fill-color", default="255,215,0")
    g3.add_argument("--fill-alpha", type=float, default=0.18)
    g3.add_argument("--edge-width", type=float, default=2)
    g3.add_argument("--no-labels", dest="label_ids", action="store_false")
    g3.set_defaults(label_ids=True)

    g4 = ap.add_argument_group("输出选项")
    g4.add_argument("--save-mask", action="store_true")
    g4.add_argument("--save-vector", action="store_true")
    g4.add_argument("--debug", action="store_true")
    g4.add_argument("--no-csv", dest="write_csv", action="store_false")
    g4.set_defaults(write_csv=True)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    p = ap.parse_args(argv)
    src = Path(p.input)
    if not src.exists():
        print(f"错误：输入路径不存在：{src}", file=sys.stderr)
        return 2

    out_dir = Path(p.out) if p.out else (
        src / "shoal_v2_out" if src.is_dir() else src.parent / "shoal_v2_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    images = list(_iter_images(src, p.recursive))
    if p.limit > 0:
        images = images[: p.limit]
    if not images:
        print(f"错误：{src} 中没有找到支持的图像文件", file=sys.stderr)
        return 2

    params = Params(sat_max=p.sat_max, sand_margin=p.sand_margin,
                    corridor_ratio=p.corridor_ratio, corridor_mode=p.corridor_mode,
                    min_ring_water=p.min_ring_water, edge_ring_water=p.edge_ring_water,
                    surround_min=p.surround_min, gli_min=p.gli_min,
                    min_area=p.min_area, min_area_ratio=p.min_area_ratio,
                    max_area_ratio=p.max_area_ratio, merge_radius=p.merge_radius,
                    near_dist=p.near_dist, near_frac=p.near_frac, min_fill=p.min_fill,
                    spec_s_max=p.spec_s_max, spec_v_margin=p.spec_v_margin,
                    spec_ring=p.spec_ring, spec_edge_ring=p.spec_edge_ring,
                    verify_spectral=p.verify_spectral,
                    do_refine=p.do_refine, zoom=p.zoom, lat_ref=p.lat_ref,
                    image_west=p.lon_lat[0] if p.lon_lat else None,
                    image_north=p.lon_lat[1] if p.lon_lat else None,
                    fill_color=p.fill_color, edge_color=p.edge_color,
                    fill_alpha=p.fill_alpha, edge_width=p.edge_width,
                    label_ids=p.label_ids, save_mask=p.save_mask,
                    save_vector=p.save_vector, debug=p.debug)

    records, all_params = [], {}
    all_cands = []
    n_ok = n_fail = total_bars = 0
    t_start = time.time()

    if p.workers > 1 and len(images) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        tasks = [(str(x), str(out_dir), params) for x in images]
        done = 0
        with ProcessPoolExecutor(max_workers=p.workers) as ex:
            futures = {ex.submit(_pool_task, t): t[0] for t in tasks}
            for fut in as_completed(futures):
                path_str, recs, n_bars, dt, pa, cands, err = fut.result()
                done += 1
                if err:
                    n_fail += 1
                    print(f"[{done}/{len(images)}] {Path(path_str).name}: 失败 {err}",
                          file=sys.stderr)
                else:
                    records.extend(recs); all_params[Path(path_str).name] = pa
                    all_cands.extend(cands)
                    n_ok += 1; total_bars += n_bars
                    if not p.quiet:
                        print(f"[{done}/{len(images)}] {Path(path_str).name}: "
                              f"洲滩 {n_bars} 处 ({dt:.2f}s)")
    else:
        for k, path in enumerate(images, 1):
            try:
                recs, n_bars, dt, pa, cands = process_one(path, out_dir, params)
                records.extend(recs); all_params[path.name] = pa
                all_cands.extend(cands)
                n_ok += 1; total_bars += n_bars
                if not p.quiet:
                    print(f"[{k}/{len(images)}] {path.name}: 洲滩 {n_bars} 处 ({dt:.2f}s)")
            except Exception as e:
                n_fail += 1
                print(f"[{k}/{len(images)}] {path.name}: 失败 {e}", file=sys.stderr)

    records.sort(key=lambda r: (r["image"], r["shoal_id"]))
    if p.write_csv:
        with open(out_dir / "shoals.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(records[0].keys()) if records else [])
            w.writeheader()
            w.writerows(records)
        with open(out_dir / "candidates.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_cands[0].keys()) if all_cands else [])
            w.writeheader()
            w.writerows(all_cands)
        print(f"统计表：{out_dir / 'shoals.csv'}（候选表：candidates.csv）")
    with open(out_dir / "params.json", "w", encoding="utf-8") as fh:
        json.dump(all_params, fh, ensure_ascii=False, indent=1)

    print(f"完成：{n_ok} 张成功，{n_fail} 张失败，共识别洲滩 {total_bars} 处，"
          f"用时 {time.time() - t_start:.1f}s")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
