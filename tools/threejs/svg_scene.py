#!/usr/bin/env python3
"""Generate SVG vector scenes from the three.js scene schema.

The schema-v2 vector (297 floats) decodes to scene fields (objects, camera,
lights, background).  This tool projects the primitives through the scene
camera into a 2D SVG drawing (painter's algorithm, flat directional + ambient
shading) so the same head output can be rendered as vector graphics without a
WebGL runtime.  Optional rasterisation uses headless Chrome to compare against
the dataset reference previews (same metrics as render_scene.py).

Usage (predictions from target npz):
  python tools/threejs/svg_scene.py --scenes scenes.npz --pred-npz pred.npz \
      --previews-dir previews-by-id --out-dir renders-svg --ids <id1,id2,...>

Usage (router image/text input):
  python tools/threejs/svg_scene.py --scenes scenes.npz --previews-dir previews-by-id \
      --out-dir renders-svg --router-url http://127.0.0.1:9931 \
      --router-model Qwen3.5-4B-3D-Coder.Q4_K_M --image-input --ids <id1,id2,...>
"""
import argparse
import base64
import io
import json
import math
import os
import subprocess
import sys
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_scene import (  # noqa: E402
    decode_fields, encode_image_data_url, find_preview, image_compare, post_json,
)

W, H = 800, 600
UP = np.array([0.0, 1.0, 0.0], dtype=np.float64)


def v3(x):
    return np.array([float(x[0]), float(x[1]), float(x[2])], dtype=np.float64)


def rot_xyz(r):
    rx, ry, rz = [float(v) for v in r]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def box_mesh(sx, sy, sz, seg=1):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    v = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)
    f = [
        [4, 5, 6, 7], [1, 0, 3, 2], [5, 1, 2, 6], [0, 4, 7, 3],
        [7, 6, 2, 3], [0, 1, 5, 4],
    ]
    return v, f


def prism_mesh(sx, sy, sz, seg=12, top_scale=1.0):
    rx, rz = sx * 0.25, sz * 0.25
    v = []
    for i in range(seg):
        a = 2.0 * math.pi * i / seg
        v.append([rx * math.cos(a), sy * 0.5, rz * math.sin(a)])
    for i in range(seg):
        a = 2.0 * math.pi * i / seg
        v.append([rx * top_scale * math.cos(a), -sy * 0.5, rz * top_scale * math.sin(a)])
    f = []
    for i in range(seg):
        j = (i + 1) % seg
        f.append([i, j, seg + j, seg + i])
    f.append(list(range(seg))[::-1])
    f.append([seg + i for i in range(seg)])
    return np.array(v, dtype=np.float64), f


def sphere_mesh(sx, sy, sz, seg=10, rings=6):
    v = []
    f = []
    for r in range(rings + 1):
        phi = math.pi * r / rings
        for s in range(seg):
            th = 2.0 * math.pi * s / seg
            v.append([0.5 * math.sin(phi) * math.cos(th),
                      0.5 * math.cos(phi),
                      0.5 * math.sin(phi) * math.sin(th)])
    for r in range(rings):
        for s in range(seg):
            a = r * seg + s
            b = r * seg + (s + 1) % seg
            c = (r + 1) * seg + (s + 1) % seg
            d = (r + 1) * seg + s
            f.append([a, b, c, d])
    # drop zero-area pole faces
    out = []
    for q in f:
        p = [np.asarray(v[i], dtype=np.float64) for i in q]
        area = np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
        if area > 1e-12:
            out.append(q)
    v = np.array(v, dtype=np.float64) * np.array([sx, sy, sz])
    return v, out


def torus_mesh(sx, sy, sz, seg=12, tube_seg=6):
    tube = max(sy * 0.5, 0.001)
    major = max(sx * 0.5 - tube, 0.001)
    v = []
    for i in range(seg):
        a = 2.0 * math.pi * i / seg
        for j in range(tube_seg):
            b = 2.0 * math.pi * j / tube_seg
            r = major + tube * math.cos(b)
            v.append([r * math.cos(a), tube * math.sin(b), r * math.sin(a)])
    f = []
    for i in range(seg):
        for j in range(tube_seg):
            a = i * tube_seg + j
            b = ((i + 1) % seg) * tube_seg + j
            c = ((i + 1) % seg) * tube_seg + (j + 1) % tube_seg
            d = i * tube_seg + (j + 1) % tube_seg
            f.append([a, b, c, d])
    return np.array(v, dtype=np.float64), f


def polyhedron_mesh(sx, sy, sz):
    ln = (1.0 + math.sqrt(5.0)) / 2.0
    v = np.array([
        [-1, ln, 0], [1, ln, 0], [-1, -ln, 0], [1, -ln, 0],
        [0, -1, ln], [0, 1, ln], [0, -1, -ln], [0, 1, -ln],
        [ln, 0, -1], [ln, 0, 1], [-ln, 0, -1], [-ln, 0, 1],
    ], dtype=np.float64)
    v = v / np.linalg.norm(v, axis=1, keepdims=True) * 0.5
    f = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    return v * np.array([sx, sy, sz]), f


def flat_mesh(sx, sy, sz):
    hx, hy = sx * 0.5, sy * 0.5
    v = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]], dtype=np.float64)
    return v, [[0, 1, 2, 3]]


def primitive_mesh(o):
    typ = o["type"]
    sx, sy, sz = [max(float(v), 0.001) for v in o["size"]]
    if typ == "cylinder":
        return prism_mesh(sx, sy, sz, top_scale=1.0)
    if typ == "cone":
        return prism_mesh(sx, sy, sz, top_scale=0.02)
    if typ == "sphere":
        return sphere_mesh(sx, sy, sz)
    if typ == "torus":
        return torus_mesh(sx, sy, sz)
    if typ == "polyhedron":
        return polyhedron_mesh(sx, sy, sz)
    if typ == "flat":
        return flat_mesh(sx, sy, sz)
    return box_mesh(sx, sy, sz)


def srgb_to_linear(c):
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c):
    c = max(0.0, min(1.0, float(c)))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


def camera_view(fields):
    cam = fields["camera"]
    target = v3(cam["target"])
    az, el, dist = float(cam["azimuth"]), float(cam["elevation"]), max(float(cam["distance"]), 0.05)
    pos = target + dist * np.array([
        math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
    fwd = target - pos
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    right = np.cross(fwd, UP)
    if np.linalg.norm(right) < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)
    return pos, right, up, fwd, float(cam["fov"]), target


def generate_svg(fields, width=W, height=H):
    pos, right, up, fwd, fov, target = camera_view(fields)
    f = (height * 0.5) / math.tan(math.radians(fov) * 0.5)
    light = fields["lights"]
    sun_d = v3(light["directional"]["direction"])
    sun_d = sun_d / (np.linalg.norm(sun_d) + 1e-12)
    sun_col = np.array([srgb_to_linear(c) for c in light["directional"]["color"]], dtype=np.float64)
    sun_int = float(light["directional"]["intensity"])
    amb_col = np.array([srgb_to_linear(c) for c in light["ambient"]["color"]], dtype=np.float64)
    amb_int = float(light["ambient"]["intensity"])
    bg = fields["background"]
    bg_hex = "#%02x%02x%02x" % tuple(int(round(max(0.0, min(1.0, float(c))) * 255)) for c in bg)

    faces = []
    for o in fields["objects"]:
        v, flist = primitive_mesh(o)
        R = rot_xyz(o["rotation"])
        p = v3(o["position"])
        vw = (v @ R.T) + p
        base_col = np.array([srgb_to_linear(c) for c in o["color"]], dtype=np.float64)
        for q in flist:
            pts = vw[q]
            n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n = n / nn
            center = pts.mean(axis=0)
            view = pos - center
            if np.dot(n, view) < 0:
                n = -n
            ndl = max(0.0, float(np.dot(n, sun_d)))
            col = base_col * (amb_col * amb_int + sun_col * sun_int * ndl)
            col = np.clip([linear_to_srgb(c) for c in col], 0.0, 1.0)
            # project
            rel = pts - pos
            xc = rel @ right
            yc = rel @ up
            zc = rel @ fwd
            if np.any(zc <= 1e-3):
                continue
            u = width * 0.5 + f * xc / zc
            vv = height * 0.5 - f * yc / zc
            depth = float((center - pos) @ fwd)
            faces.append((depth, np.stack([u, vv], axis=1), col))
    faces.sort(key=lambda t: -t[0])
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (
            width, height, width, height),
        '<rect width="%d" height="%d" fill="%s"/>' % (width, height, bg_hex),
    ]
    for depth, uv, col in faces:
        pts = " ".join("%.2f,%.2f" % (float(x), float(y)) for x, y in uv)
        fill = "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in col)
        parts.append('<polygon points="%s" fill="%s" stroke="%s" stroke-width="0.4"/>' % (pts, fill, fill))
    parts.append('</svg>')
    return "\n".join(parts) + "\n"


def rasterize_svg(svg_path, png_path, width=W, height=H, timeout=60):
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    # embed the SVG in an HTML page so headless Chrome screenshots exactly the viewport
    html_path = os.path.splitext(png_path)[0] + ".html"
    with open(svg_path, "r") as f:
        svg_text = f.read()
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;overflow:hidden;background:#000}"
        "svg{display:block}</style></head><body>%s</body></html>" % svg_text
    )
    with open(html_path, "w") as f:
        f.write(html)
    cmd = [
        "/opt/google/chrome/chrome", "--headless=new", "--no-sandbox",
        "--disable-dev-shm-usage", "--hide-scrollbars",
        "--window-size=%d,%d" % (width, height),
        "--screenshot=" + png_path, "file://" + os.path.abspath(html_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if not os.path.exists(png_path) or os.path.getsize(png_path) < 200:
        raise RuntimeError("chrome svg raster failed rc=%d: %s" % (
            res.returncode, res.stderr.decode("utf-8", "ignore")[-400:]))
    return png_path


def make_grid(rows, out_png):
    cell_w, cell_h = 550, 412
    cols = len(rows[0])
    grid = Image.new("RGB", (cell_w * cols, (cell_h + 24) * len(rows)), (20, 20, 24))
    draw = ImageDraw.Draw(grid)
    labels = ("reference", "gt svg", "head svg")
    for r, row in enumerate(rows):
        for c, p in enumerate(row):
            im = Image.open(p).convert("RGB").resize((cell_w, cell_h), Image.BILINEAR)
            grid.paste(im, (c * cell_w, r * (cell_h + 24) + 24))
            if r == 0:
                draw.text((c * cell_w + 8, 5), labels[c], fill=(240, 240, 240))
    grid.save(out_png)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--previews-dir")
    ap.add_argument("--pred-npz")
    ap.add_argument("--router-url")
    ap.add_argument("--router-model")
    ap.add_argument("--image-input", action="store_true")
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--split", default="validation")
    args = ap.parse_args()
    sc = np.load(args.scenes, allow_pickle=True)
    ids = [str(x) for x in sc["ids"]]
    splits = [str(x) for x in sc["splits"]]
    prompts = [str(x) for x in sc["prompts"]]
    targets = np.asarray(sc["targets"], np.float32)
    idx = {rid: i for i, rid in enumerate(ids)}
    selected = [x.strip() for x in args.ids.split(",") if x.strip()]
    if not selected:
        selected = [ids[i] for i in range(len(ids)) if splits[i] == args.split][:args.limit]
    pred_targets = None
    if args.pred_npz:
        pd = np.load(args.pred_npz, allow_pickle=True)
        pid = [str(x) for x in pd["ids"]]
        pred_targets = {rid: np.asarray(pd["targets"][i], np.float32) for i, rid in enumerate(pid)}
    os.makedirs(args.out_dir, exist_ok=True)
    report = {"ids": selected, "images": {}, "renderer": "svg"}
    rows = []
    for rid in selected:
        if rid not in idx:
            raise SystemExit("id not in scenes: " + rid)
        i = idx[rid]
        gt_fields = decode_fields(targets[i])
        gt_svg = os.path.join(args.out_dir, "gt", rid + ".svg")
        os.makedirs(os.path.dirname(gt_svg), exist_ok=True)
        with open(gt_svg, "w") as f:
            f.write(generate_svg(gt_fields))
        gt_png = rasterize_svg(gt_svg, os.path.join(args.out_dir, "gt", rid + ".png"))
        head_fields = None
        head_png = None
        entry = {"prompt": prompts[i], "split": splits[i]}
        if args.router_url:
            if args.image_input:
                ref_for_input = find_preview(args.previews_dir, splits[i], rid) if args.previews_dir else None
                if not ref_for_input:
                    raise SystemExit("image input needs preview image for " + rid)
                body = {"model": args.router_model, "task": "threejs_scene", "prompt": "",
                        "image_b64": encode_image_data_url(ref_for_input)}
            else:
                body = {"model": args.router_model, "task": "threejs_scene", "prompt": prompts[i]}
            res = post_json(args.router_url.rstrip("/") + "/generate", body)
            if "fields" not in res:
                raise SystemExit("router response has no fields: %s" % json.dumps(res)[:600])
            head_fields = res["fields"]
            head_svg = os.path.join(args.out_dir, "head", rid + ".svg")
            os.makedirs(os.path.dirname(head_svg), exist_ok=True)
            with open(head_svg, "w") as f:
                f.write(generate_svg(head_fields))
            head_png = rasterize_svg(head_svg, os.path.join(args.out_dir, "head", rid + ".png"))
            entry["seconds"] = res.get("seconds")
        elif pred_targets is not None and rid in pred_targets:
            head_fields = decode_fields(pred_targets[rid])
            head_svg = os.path.join(args.out_dir, "head", rid + ".svg")
            os.makedirs(os.path.dirname(head_svg), exist_ok=True)
            with open(head_svg, "w") as f:
                f.write(generate_svg(head_fields))
            head_png = rasterize_svg(head_svg, os.path.join(args.out_dir, "head", rid + ".png"))
        ref = find_preview(args.previews_dir, splits[i], rid) if args.previews_dir else None
        entry["reference"] = ref
        entry["gt_svg"] = gt_svg
        entry["gt_render"] = gt_png
        entry["head_svg"] = os.path.join(args.out_dir, "head", rid + ".svg") if head_png else None
        entry["head_render"] = head_png
        entry["head_fields"] = head_fields
        if ref:
            entry["gt_vs_ref"] = image_compare(gt_png, ref)
            if head_png:
                entry["head_vs_ref"] = image_compare(head_png, ref)
                entry["head_vs_gt"] = image_compare(head_png, gt_png)
        report["images"][rid] = entry
        if ref:
            rows.append([ref, gt_png] + ([head_png] if head_png else []))
        print(rid, json.dumps({k: v for k, v in entry.items() if k.endswith("_ref") or k.endswith("_gt")}), flush=True)
    if rows:
        report["grid"] = make_grid(rows, os.path.join(args.out_dir, "comparison-grid.png"))
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", os.path.join(args.out_dir, "report.json"))


if __name__ == "__main__":
    main()
