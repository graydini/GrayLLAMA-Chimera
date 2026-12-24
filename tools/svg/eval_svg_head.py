#!/usr/bin/env python3
"""Evaluate the served SVG generator head (text and image input) on held-out
items: call router /generate task svg_generator, rasterize the returned SVG
with headless Chrome, compare to the reference preview and build a grid.

Usage:
  python tools/svg/eval_svg_head.py \
      --items ~/svg-data/svg-items-compact.npz \
      --previews-dir ~/svg-data/previews-by-id \
      --router-url http://127.0.0.1:9931 --router-model Qwen3.5-4B-3D-Coder.Q4_K_M \
      --out-dir ~/svg-data/renders-svg-head --limit 8
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "threejs"))
from render_scene import encode_image_data_url, find_preview, image_compare, post_json  # noqa: E402

W, H = 448, 448


def rasterize(svg_text, png_path, timeout=60):
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    html_path = os.path.splitext(png_path)[0] + ".html"
    with open(html_path, "w") as f:
        f.write(
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<style>html,body{margin:0;padding:0;overflow:hidden;background:#fff}"
            "svg{display:block;width:%dpx;height:%dpx}</style></head><body>%s</body></html>"
            % (W, H, svg_text))
    cmd = [
        "/opt/google/chrome/chrome", "--headless=new", "--no-sandbox",
        "--disable-dev-shm-usage", "--hide-scrollbars",
        "--window-size=%d,%d" % (W, H), "--screenshot=" + png_path,
        "file://" + os.path.abspath(html_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if not os.path.exists(png_path) or os.path.getsize(png_path) < 200:
        raise RuntimeError("chrome raster failed rc=%d: %s" % (
            res.returncode, res.stderr.decode("utf-8", "ignore")[-300:]))
    return png_path


def make_grid(rows, out_png):
    cell = 448
    cols = len(rows[0])
    grid = Image.new("RGB", (cell * cols, (cell + 22) * len(rows)), (20, 20, 24))
    draw = ImageDraw.Draw(grid)
    labels = ("reference", "text->SVG", "image->SVG")
    for r, row in enumerate(rows):
        for c, p in enumerate(row):
            im = Image.open(p).convert("RGB").resize((cell, cell), Image.BILINEAR)
            grid.paste(im, (c * cell, r * (cell + 22) + 22))
            if r == 0:
                draw.text((c * cell + 8, 4), labels[c], fill=(240, 240, 240))
    grid.save(out_png)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--previews-dir", required=True)
    ap.add_argument("--router-url", required=True)
    ap.add_argument("--router-model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=8)
    args = ap.parse_args()
    it = np.load(args.items, allow_pickle=True)
    ids = [str(x) for x in it["ids"]]
    splits = [str(x) for x in it["splits"]]
    prompts = [str(x) for x in it["prompts"]]
    names = [str(x) for x in it["names"]]
    val_ids = [i for i in ids if splits[ids.index(i)] == "validation"]
    selected = [x.strip() for x in args.ids.split(",") if x.strip()] or val_ids[:args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    base = args.router_url.rstrip("/") + "/generate"
    rows = []
    report = {"ids": selected, "images": {}}
    for rid in selected:
        i = ids.index(rid)
        ref = find_preview(args.previews_dir, "validation", rid)
        out = {"name": names[i], "prompt": prompts[i], "reference": ref}
        text_png = image_png = None
        res_t = post_json(base, {"model": args.router_model, "task": "svg_generator",
                                 "prompt": prompts[i]})
        svg_t = res_t.get("svg", "")
        out["text_seconds"] = res_t.get("seconds")
        if svg_t:
            sp = os.path.join(args.out_dir, "text", rid + ".svg")
            os.makedirs(os.path.dirname(sp), exist_ok=True)
            with open(sp, "w") as f:
                f.write(svg_t)
            text_png = rasterize(svg_t, os.path.join(args.out_dir, "text", rid + ".png"))
            out["text_svg"] = sp
        res_i = post_json(base, {"model": args.router_model, "task": "svg_generator",
                                 "prompt": "",
                                 "image_b64": encode_image_data_url(ref)})
        svg_i = res_i.get("svg", "")
        out["image_seconds"] = res_i.get("seconds")
        if svg_i:
            sp = os.path.join(args.out_dir, "image", rid + ".svg")
            os.makedirs(os.path.dirname(sp), exist_ok=True)
            with open(sp, "w") as f:
                f.write(svg_i)
            image_png = rasterize(svg_i, os.path.join(args.out_dir, "image", rid + ".png"))
            out["image_svg"] = sp
        if ref and text_png:
            out["text_vs_ref"] = image_compare(text_png, ref)
        if ref and image_png:
            out["image_vs_ref"] = image_compare(image_png, ref)
        report["images"][rid] = out
        if ref and text_png and image_png:
            rows.append([ref, text_png, image_png])
        print(rid, json.dumps({k: v for k, v in out.items() if k.endswith("_ref") or k.endswith("seconds")}), flush=True)
    if rows:
        report["grid"] = make_grid(rows, os.path.join(args.out_dir, "comparison-grid.png"))
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", os.path.join(args.out_dir, "report.json"))


if __name__ == "__main__":
    main()
