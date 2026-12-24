#!/usr/bin/env python3
"""Decode scene fields to three.js code, render them, and compare to reference previews.

The schema vector layout matches tools/threejs/extract_scenes.py.  Rendering runs
generated three.js HTML in headless Chrome (SwiftShader WebGL) and screenshots the
canvas.  Comparison against the dataset reference preview is a rough image check:
downsampled RGB mean absolute error and cosine similarity, plus a foreground
fraction check that catches empty/blank renders.

Usage (predictions from a target npz):
  python tools/threejs/render_scene.py --scenes scenes.npz --pred-npz pred.npz \
      --out-dir renders --ids <id1,id2,...>

Usage (prompt -> router /generate task threejs_scene -> fields -> render):
  python tools/threejs/render_scene.py --scenes scenes.npz --out-dir renders \
      --router-url http://127.0.0.1:9931 --router-model Qwen3.5-4B-3D-Coder.Q4_K_M \
      --ids <id1,id2,...>
"""
import argparse
import base64
import glob
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

SHAPE_TYPES = ["box", "cylinder", "cone", "sphere", "torus", "polyhedron", "flat", "other"]
N_OBJECTS = 12
N_SHAPE = len(SHAPE_TYPES)
OBJ_DIM = 1 + N_SHAPE + 14  # 23
SCENE_OFF = N_OBJECTS * OBJ_DIM
TARGET_DIM = SCENE_OFF + 21  # 297
W, H = 1100, 800


def decode_fields(t):
    t = np.asarray(t, dtype=np.float32).reshape(-1)
    objects = []
    for i in range(N_OBJECTS):
        s = t[i * OBJ_DIM:(i + 1) * OBJ_DIM]
        if s[0] < 0.5:
            continue
        shape = SHAPE_TYPES[int(np.argmax(s[1:1 + N_SHAPE]))]
        k = 1 + N_SHAPE
        objects.append({
            "type": shape,
            "position": [float(v) for v in s[k:k + 3]],
            "size": [float(v) for v in s[k + 3:k + 6]],
            "rotation": [float(v) for v in s[k + 6:k + 9]],
            "color": [float(v) for v in s[k + 9:k + 12]],
            "metalness": float(s[k + 12]),
            "roughness": float(s[k + 13]),
        })
    sc = t[SCENE_OFF:SCENE_OFF + 21]
    return {
        "objects": objects,
        "background": [float(v) for v in sc[0:3]],
        "camera": {
            "azimuth": float(sc[3]),
            "elevation": float(sc[4]),
            "distance": float(sc[5]),
            "fov": float(sc[6]),
            "target": [float(v) for v in sc[7:10]],
        },
        "lights": {
            "directional": {
                "direction": [float(v) for v in sc[10:13]],
                "color": [float(v) for v in sc[13:16]],
                "intensity": float(sc[16]),
            },
            "ambient": {
                "color": [float(v) for v in sc[17:20]],
                "intensity": float(sc[20]),
            },
        },
    }


def _args(a):
    return ",".join("%.5f" % float(v) for v in a)


def srgb_to_linear(c):
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def codegen_html(fields, three_src, width=W, height=H):
    objs_js = []
    for o in fields["objects"]:
        typ = o["type"]
        sx, sy, sz = o["size"]
        sx = max(sx, 0.01)
        sy = max(sy, 0.01)
        sz = max(sz, 0.01)
        mat_extra = ""
        if typ == "cylinder":
            r = max(0.25 * (sx + sz), 0.001)
            geo = "new THREE.CylinderGeometry(%.5f,%.5f,%.5f,24)" % (r, r, sy)
        elif typ == "cone":
            r = max(0.25 * (sx + sz), 0.001)
            geo = "new THREE.ConeGeometry(%.5f,%.5f,24)" % (r, sy)
        elif typ == "sphere":
            geo = "new THREE.SphereGeometry(0.5,24,16)"
        elif typ == "polyhedron":
            geo = "new THREE.IcosahedronGeometry(0.5,0)"
        elif typ == "torus":
            tube = max(sy * 0.5, 0.001)
            major = max(sx * 0.5 - tube, 0.001)
            geo = "new THREE.TorusGeometry(%.5f,%.5f,16,32)" % (major, tube)
            mat_extra = ",side:THREE.DoubleSide"
        elif typ == "flat":
            geo = "new THREE.PlaneGeometry(%.5f,%.5f)" % (sx, sy)
            mat_extra = ",side:THREE.DoubleSide"
        else:
            geo = "new THREE.BoxGeometry(%.5f,%.5f,%.5f)" % (sx, sy, sz)
        n = len(objs_js)
        scale_js = "m_%d.scale.set(%.5f,%.5f,%.5f);" % (n, sx, sy, sz) if typ in ("sphere", "polyhedron") else ""
        col = [srgb_to_linear(v) for v in o["color"]]
        objs_js.append(
            "const m_%d = new THREE.Mesh(%s, new THREE.MeshStandardMaterial({color:new THREE.Color(%s),metalness:%.4f,roughness:%.4f%s}));"
            "m_%d.position.set(%s);m_%d.rotation.set(%s);%sscene.add(m_%d);" % (
                n, geo, _args(col), o["metalness"], o["roughness"], mat_extra,
                n, _args(o["position"]), n, _args(o["rotation"]),
                scale_js, n)
        )
    cam = fields["camera"]
    light = fields["lights"]
    px = cam["target"][0] + cam["distance"] * math.cos(cam["elevation"]) * math.sin(cam["azimuth"])
    py = cam["target"][1] + cam["distance"] * math.sin(cam["elevation"])
    pz = cam["target"][2] + cam["distance"] * math.cos(cam["elevation"]) * math.cos(cam["azimuth"])
    bg = fields["background"]
    amb = light["ambient"]
    sun = light["directional"]
    body = """
<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>three.js scene reaction</title>
<style>html,body{margin:0;padding:0;background:#000;overflow:hidden}canvas{display:block}</style></head>
<body>
<script src="%s"></script>
<script>
const WIDTH=%d, HEIGHT=%d;
const scene = new THREE.Scene();
scene.background = new THREE.Color(%s);
const renderer = new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
renderer.setPixelRatio(1);
renderer.setSize(WIDTH, HEIGHT);
renderer.outputEncoding = THREE.sRGBEncoding;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
document.body.appendChild(renderer.domElement);
const camera = new THREE.PerspectiveCamera(%.5f, WIDTH/HEIGHT, 0.01, 1000);
camera.position.set(%.5f, %.5f, %.5f);
camera.lookAt(%s);
scene.add(new THREE.AmbientLight(new THREE.Color(%s), %.5f));
const sun = new THREE.DirectionalLight(new THREE.Color(%s), %.5f);
sun.position.set(%.5f, %.5f, %.5f);
sun.target.position.set(%s);
scene.add(sun); scene.add(sun.target);
%s
renderer.render(scene, camera);
window.__done = true;
</script>
</body></html>
""" % (
        three_src, width, height,
        _args(bg), cam["fov"], px, py, pz, _args(cam["target"]),
        _args([srgb_to_linear(v) for v in amb["color"]]), amb["intensity"],
        _args([srgb_to_linear(v) for v in sun["color"]]), sun["intensity"],
        cam["target"][0] + sun["direction"][0] * 10.0,
        cam["target"][1] + sun["direction"][1] * 10.0,
        cam["target"][2] + sun["direction"][2] * 10.0,
        _args(cam["target"]),
        "\n".join(objs_js),
    )
    return body


def render_html(html, out_png, width=W, height=H, tmpdir=None, timeout=60):
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    html_path = os.path.join(tmpdir or os.path.dirname(os.path.abspath(out_png)),
                             os.path.splitext(os.path.basename(out_png))[0] + ".html")
    with open(html_path, "w") as f:
        f.write(html)
    cmd = [
        "/opt/google/chrome/chrome", "--headless=new", "--no-sandbox",
        "--disable-dev-shm-usage", "--enable-unsafe-swiftshader",
        "--use-gl=angle", "--use-angle=swiftshader", "--hide-scrollbars",
        "--window-size=%d,%d" % (width, height),
        "--screenshot=" + out_png, "file://" + html_path,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    if not os.path.exists(out_png) or os.path.getsize(out_png) < 200:
        raise RuntimeError("chrome render failed rc=%d: %s" % (res.returncode, res.stderr.decode("utf-8", "ignore")[-500:]))
    return out_png


def load_rgb(path, size=(128, 128)):
    im = Image.open(path).convert("RGB")
    return np.asarray(im.resize(size, Image.BILINEAR), dtype=np.float32) / 255.0, im


def image_compare(head_png, ref_png):
    a, _ = load_rgb(head_png)
    b, _ = load_rgb(ref_png)
    mae = float(np.abs(a - b).mean())
    ca = a.reshape(-1) - a.reshape(-1).mean()
    cb = b.reshape(-1) - b.reshape(-1).mean()
    cos = float((ca @ cb) / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-8))
    full = np.asarray(Image.open(head_png).convert("RGB"), dtype=np.float32) / 255.0
    # foreground = pixels that differ from the median background colour
    bg = np.median(full.reshape(-1, 3), axis=0)
    fg = float((np.abs(full - bg).max(axis=2) > 0.08).mean())
    return {"rgb_mae": mae, "centered_cosine": cos, "foreground_fraction": fg}


def make_grid(rows, out_png, labels=("reference", "schema target render", "head render")):
    cell_w, cell_h = 550, 400
    cols = len(rows[0])
    grid = Image.new("RGB", (cell_w * cols, (cell_h + 24) * len(rows)), (20, 20, 24))
    draw = ImageDraw.Draw(grid)
    for r, row in enumerate(rows):
        for c, p in enumerate(row):
            im = Image.open(p).convert("RGB").resize((cell_w, cell_h), Image.BILINEAR)
            grid.paste(im, (c * cell_w, r * (cell_h + 24) + 24))
            if r == 0:
                draw.text((c * cell_w + 8, 5), labels[c], fill=(240, 240, 240))
    grid.save(out_png)
    return out_png


def post_json(url, body, timeout=600):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def find_preview(previews_dir, split, rid):
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = os.path.join(previews_dir, split, rid + ext)
        if os.path.exists(p):
            return p
    m = glob.glob(os.path.join(previews_dir, split, rid + ".*"))
    return m[0] if m else None


def encode_image_data_url(path, max_side=448, quality=90):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    scale = min(1.0, float(max_side) / float(max(w, h)))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    if (nw, nh) != (w, h):
        im = im.resize((nw, nh), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--previews-dir")
    ap.add_argument("--three-js", default=os.path.expanduser("~/threejs-data/vendor/three.min.js"))
    ap.add_argument("--pred-npz")
    ap.add_argument("--router-url")
    ap.add_argument("--router-model")
    ap.add_argument("--image-input", action="store_true")
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--split", default="validation")
    args = ap.parse_args()
    sc = np.load(args.scenes, allow_pickle=True)
    ids = [str(x) for x in sc["ids"]]
    splits = [str(x) for x in sc["splits"]]
    prompts = [str(x) for x in sc["prompts"]]
    targets = np.asarray(sc["targets"], dtype=np.float32)
    idx = {rid: i for i, rid in enumerate(ids)}
    selected = [x.strip() for x in args.ids.split(",") if x.strip()]
    if not selected:
        selected = [ids[i] for i in range(len(ids)) if splits[i] == args.split][:args.limit]
    pred_targets = None
    if args.pred_npz:
        pd = np.load(args.pred_npz, allow_pickle=True)
        pid = [str(x) for x in pd["ids"]]
        pred_targets = {rid: np.asarray(pd["targets"][i], dtype=np.float32) for i, rid in enumerate(pid)}
    three_src = "file://" + os.path.abspath(args.three_js)
    os.makedirs(args.out_dir, exist_ok=True)
    report = {"ids": selected, "images": {}, "router_url": args.router_url}
    rows = []
    for rid in selected:
        if rid not in idx:
            raise SystemExit("id not in scenes: " + rid)
        i = idx[rid]
        gt_fields = decode_fields(targets[i])
        gt_png = render_html(codegen_html(gt_fields, three_src), os.path.join(args.out_dir, "gt", rid + ".png"))
        head_png = None
        head_fields = None
        entry = {"prompt": prompts[i], "split": splits[i]}
        if args.router_url:
            if args.image_input:
                ref_for_input = find_preview(args.previews_dir, splits[i], rid) if args.previews_dir else None
                if not ref_for_input:
                    raise SystemExit("image input needs a preview image for " + rid)
                req_body = {
                    "model": args.router_model,
                    "task": "threejs_scene",
                    "prompt": "",
                    "image_b64": encode_image_data_url(ref_for_input),
                }
            else:
                req_body = {
                    "model": args.router_model,
                    "task": "threejs_scene",
                    "prompt": prompts[i],
                }
            res = post_json(args.router_url.rstrip("/") + "/generate", req_body)
            if "fields" not in res:
                raise SystemExit("router response has no fields: %s" % json.dumps(res)[:600])
            head_fields = res["fields"]
            head_png = render_html(codegen_html(head_fields, three_src), os.path.join(args.out_dir, "head", rid + ".png"))
            entry["seconds"] = res.get("seconds")
        elif pred_targets is not None and rid in pred_targets:
            head_fields = decode_fields(pred_targets[rid])
            head_png = render_html(codegen_html(head_fields, three_src), os.path.join(args.out_dir, "head", rid + ".png"))
        elif pred_targets is not None:
            raise SystemExit("pred npz missing id " + rid)
        ref = find_preview(args.previews_dir, splits[i], rid) if args.previews_dir else None
        entry["reference"] = ref
        entry["gt_render"] = gt_png
        entry["head_render"] = head_png
        entry["head_fields"] = head_fields
        if ref:
            entry["gt_vs_ref"] = image_compare(gt_png, ref)
            if head_png:
                entry["head_vs_ref"] = image_compare(head_png, ref)
                entry["head_vs_gt"] = image_compare(head_png, gt_png)
        report["images"][rid] = entry
        if ref:
            row = [ref, gt_png] + ([head_png] if head_png else [])
            rows.append(row)
        print(rid, json.dumps({k: v for k, v in entry.items() if k.endswith("_ref") or k.endswith("_gt")}), flush=True)
    if rows:
        grid = make_grid(rows, os.path.join(args.out_dir, "comparison-grid.png"))
        report["grid"] = grid
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", os.path.join(args.out_dir, "report.json"))


if __name__ == "__main__":
    main()
