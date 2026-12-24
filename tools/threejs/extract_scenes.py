#!/usr/bin/env python3
"""Extract compact scene targets (schema v2) for the three.js system-one head.

Ground truth sources per example:

* code_dumps*.jsonl: output of dump_code_primitives.py (headless Chrome executing
  the dataset's standalone three.js page with the real three@0.160.0 module,
  WebGLRenderer stubbed).  The asset root passed to GLTFExporter is traversed
  and every mesh records its exact three.js geometry type + parameters, world
  transform, material color/metalness/roughness.  Scene camera, lights and
  background are read from the live scene graph (camera target from the code
  regexes).
* data/*.parquet: prompts / titles / domains, plus fallback regex scene parse.
* meshes/*.parquet: GLB, used only for examples where the page dump fails
  (about 0.5% of examples), with an improved geometric shape classifier.

The compact schema (see schema.md):
* 12 object slots, each present + 8-way shape class + position/size/rotation/
  color/metal/rough = 23 values.  Shape is classified from the three.js
  geometry constructor (box, cylinder, cone, sphere, torus, polyhedron, flat,
  other); it is never regressed.
* repeated identical code primitives (>=3 instances) are aggregated into one
  part (their union AABB), so 12 slots hold structural groups and major parts
  instead of many copies of repeated planks/leaves.
* the 12 kept parts are sorted top-to-bottom by world y center.  Slot index is
  therefore a canonical part rank (0 = highest part), not an arbitrary order.
* the asset is moved into a canonical frame: x/z centered on the asset AABB,
  base y = 0, largest AABB dimension = 1.  Positions, sizes and camera
  target/distance are stored in this frame.
* scene fields (21): background, camera azimuth/elevation/distance/fov,
  camera target, directional light direction/color/intensity, ambient
  color/intensity.

Usage:
  python tools/threejs/extract_scenes.py --data-dir ~/threejs-data \
      --code-dumps ~/threejs-data/code_dumps_train.jsonl,~/threejs-data/code_dumps_val.jsonl \
      --out ~/threejs-data/scenes.npz
"""
import argparse
import json
import math
import os
import re
import struct

import numpy as np
import pyarrow.parquet as pq

SHAPE_TYPES = ["box", "cylinder", "cone", "sphere", "torus", "polyhedron", "flat", "other"]
N_OBJECTS = 12
PER_OBJECT = {
    "present": 1,
    "type": len(SHAPE_TYPES),
    "pos": 3,
    "size": 3,
    "rot": 3,
    "color": 3,
    "metal": 1,
    "rough": 1,
}
OBJ_DIM = sum(PER_OBJECT.values())  # 23
OBJ_CONT_DIM = 14                    # pos3 size3 rot3 color3 metal rough
SCENE_DIM = 21
TARGET_DIM = N_OBJECTS * OBJ_DIM + SCENE_DIM  # 297

TYPE_TO_SHAPE = {
    "BoxGeometry": "box",
    "RoundedBoxGeometry": "box",
    "CylinderGeometry": "cylinder",
    "ConeGeometry": "cone",
    "SphereGeometry": "sphere",
    "TorusGeometry": "torus",
    "IcosahedronGeometry": "polyhedron",
    "OctahedronGeometry": "polyhedron",
    "DodecahedronGeometry": "polyhedron",
    "TetrahedronGeometry": "polyhedron",
    "PolyhedronGeometry": "polyhedron",
    "PlaneGeometry": "flat",
    "CircleGeometry": "flat",
    "RingGeometry": "flat",
    "ShapeGeometry": "flat",
    "ExtrudeGeometry": "other",
    "TubeGeometry": "other",
    "LatheGeometry": "other",
    "CapsuleGeometry": "other",
    "BufferGeometry": "other",
    "ConvexGeometry": "other",
}


def hex_to_rgb(text):
    s = str(text).strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    try:
        v = int(s[:6], 16)
        return np.array([(v >> 16 & 255) / 255.0, (v >> 8 & 255) / 255.0, (v & 255) / 255.0],
                        dtype=np.float64)
    except Exception:
        return np.array([0.8, 0.8, 0.8], dtype=np.float64)


def euler_xyz_to_matrix(e):
    """three.js Euler order 'XYZ': R = Rx @ Ry @ Rz."""
    x, y, z = float(e[0]), float(e[1]), float(e[2])
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz


def rotated_half_extents(size, rot):
    r = np.abs(euler_xyz_to_matrix(rot))
    return 0.5 * (r @ np.asarray(size, dtype=np.float64))


def aabb_of_part(pos, size, rot):
    half = rotated_half_extents(size, rot)
    pos = np.asarray(pos, dtype=np.float64)
    return pos - half, pos + half


def _param_key(params):
    items = []
    for k in sorted(params or {}):
        v = params[k]
        if isinstance(v, (int, float)):
            items.append((k, round(float(v), 3)))
    return tuple(items)


def part_signature(p):
    return (p["shape"], _param_key(p["params"]), p["color_hex"],
            round(p["metal"], 2), round(p["rough"], 2), p.get("mat_type", ""))


def parts_from_dump(dump):
    parts = []
    for m in dump.get("meshes", []):
        size = [max(0.0, float(v)) for v in m["size"]]
        if max(size) <= 1e-7:
            continue
        shape = TYPE_TO_SHAPE.get(m.get("type", ""), "other")
        col = hex_to_rgb(m.get("color", "cccccc"))
        parts.append({
            "shape": shape,
            "params": m.get("params", {}),
            "pos": np.asarray(m["pos"], dtype=np.float64),
            "size": np.asarray(size, dtype=np.float64),
            "rot": np.asarray(m["rot"], dtype=np.float64),
            "color": col,
            "color_hex": str(m.get("color", "cccccc")).lower(),
            "metal": float(np.clip(m.get("metal", 0.0), 0.0, 1.0)),
            "rough": float(np.clip(m.get("rough", 1.0), 0.0, 1.0)),
            "mat_type": m.get("matType", ""),
        })
    return parts


def aggregate_parts(parts):
    """Collapse repeated identical primitives (>=3) into one union-AABB part."""
    groups = {}
    order = []
    for p in parts:
        sig = part_signature(p)
        if sig not in groups:
            groups[sig] = []
            order.append(sig)
        groups[sig].append(p)
    out = []
    for sig in order:
        g = groups[sig]
        if len(g) < 3:
            out.extend(g)
            continue
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        for p in g:
            a, b = aabb_of_part(p["pos"], p["size"], p["rot"])
            lo = np.minimum(lo, a)
            hi = np.maximum(hi, b)
        size = hi - lo
        p0 = g[0]
        out.append({
            "shape": p0["shape"],
            "params": p0["params"],
            "pos": (lo + hi) * 0.5,
            "size": size,
            "rot": np.zeros(3),
            "color": p0["color"],
            "color_hex": p0["color_hex"],
            "metal": p0["metal"],
            "rough": p0["rough"],
            "mat_type": p0.get("mat_type", ""),
            "group_count": len(g),
        })
    return out


# ---------------------------------------------------------------------------
# Fallback GLB parsing (only for examples whose page dump failed)
# ---------------------------------------------------------------------------
def read_glb(blob):
    if blob[:4] != b"glTF":
        raise ValueError("not a GLB")
    jl = struct.unpack("<I", blob[12:16])[0]
    doc = json.loads(blob[20:20 + jl])
    off = 20 + jl
    bin_chunk = b""
    if off + 8 <= len(blob):
        bl = struct.unpack("<I", blob[off:off + 4])[0]
        if blob[off + 4:off + 8] == b"BIN\x00":
            bin_chunk = blob[off + 8:off + 8 + bl]
    return doc, bin_chunk


def accessor_array(doc, bin_chunk, idx):
    acc = doc["accessors"][idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    ctype = acc["componentType"]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[ctype]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    n = acc["count"]
    itemsize = np.dtype(dtype).itemsize * ncomp
    if stride and stride != itemsize:
        raw = np.frombuffer(bin_chunk, dtype=np.uint8, count=stride * (n - 1) + itemsize, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(n, itemsize), strides=(stride, 1))
        arr = np.frombuffer(rows.tobytes(), dtype=dtype).reshape(n, ncomp).astype(np.float64)
    else:
        arr = np.frombuffer(bin_chunk, dtype=dtype, count=n * ncomp, offset=start)
        arr = arr.reshape(n, ncomp).astype(np.float64)
    if ncomp == 1:
        arr = arr[:, 0]
    return arr


def node_local_matrix(node):
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    if "scale" in node:
        s = node["scale"]
        m = m @ np.diag([s[0], s[1], s[2], 1.0])
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        r = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
            [0, 0, 0, 1],
        ])
        m = r @ m
    if "translation" in node:
        tt = np.eye(4)
        tt[:3, 3] = node["translation"]
        m = tt @ m
    return m


def split_world_matrix(m):
    t = m[:3, 3].copy()
    a = m[:3, :3].copy()
    sx = float(np.linalg.norm(a[:, 0]))
    sy = float(np.linalg.norm(a[:, 1]))
    sz = float(np.linalg.norm(a[:, 2]))
    r = a.copy()
    if sx > 1e-12:
        r[:, 0] /= sx
    if sy > 1e-12:
        r[:, 1] /= sy
    if sz > 1e-12:
        r[:, 2] /= sz
    if np.linalg.det(r) < 0:
        r[:, 0] *= -1
        sx = -sx
    return t, np.array([abs(sx), abs(sy), abs(sz)]), r


def matrix_to_euler_xyz(r):
    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy > 1e-6:
        x = math.atan2(-r[1, 2], r[2, 2])
        y = math.atan2(r[0, 2], sy)
        z = math.atan2(-r[0, 1], r[0, 0])
    else:
        x = math.atan2(-r[1, 2], r[2, 2])
        y = math.atan2(r[0, 2], sy)
        z = 0.0
    return np.array([x, y, z])


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def classify_shape_v2(pos, nrm=None):
    """Geometric fallback classifier with shape classes matching the code map."""
    if pos.shape[0] < 3:
        return "other"
    lo = pos.min(axis=0)
    hi = pos.max(axis=0)
    ext = hi - lo
    diag = float(np.linalg.norm(ext))
    if diag < 1e-12:
        return "other"
    ctr = (lo + hi) * 0.5
    order = np.argsort(ext)[::-1]
    if ext[order[0]] > 0 and ext[order[2]] < 0.01 * ext[order[0]]:
        return "flat"
    # box: every vertex is a bbox corner
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    d = np.linalg.norm(pos[:, None, :] - corners[None, :, :], axis=2).min(axis=1)
    if float(d.max()) < 0.01 * diag and len(np.unique(np.round(pos, 6), axis=0)) >= 8:
        return "box"
    # cylinder / cone around Y: ring vertices at <=2 y levels (ignore cap centres)
    y = pos[:, 1]
    rho = np.sqrt(pos[:, 0] ** 2 + pos[:, 2] ** 2)
    max_rho = float(rho.max()) if len(rho) else 0.0
    ylevels = np.unique(np.round(y, 5))
    if max_rho > 1e-12 and 1 <= len(ylevels) <= 3 and ext[1] > 1e-9:
        ring_r = []
        ok = True
        for lv in ylevels:
            mask = np.abs(y - lv) < 1e-4 * max(ext[1], 1.0)
            rr = rho[mask]
            rr = rr[rr > 0.05 * max_rho]
            if len(rr) >= 3:
                ring_r.append(float(rr.mean()))
                if float(rr.std() / max(rr.mean(), 1e-9)) > 0.06:
                    ok = False
            elif len(rr) > 0:
                ok = False
        if ok and len(ring_r) >= 2:
            mi, ma = min(ring_r), max(ring_r)
            return "cone" if mi / max(ma, 1e-9) < 0.25 else "cylinder"
    # sphere / polyhedron: vertices on an ellipsoid; distinguish smooth normals
    rel = pos - ctr
    unit = rel / np.maximum(ext * 0.5, 1e-12)
    ur = np.linalg.norm(unit, axis=1)
    if len(ur) >= 4 and float(ur.std() / max(ur.mean(), 1e-9)) < 0.06:
        if nrm is not None and len(nrm) == len(pos):
            # smooth sphere: normal parallel to radial direction at every vertex
            rad = unit / np.maximum(ur[:, None], 1e-9)
            nn = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
            dots = np.abs((rad * nn).sum(axis=1))
            if float(np.median(dots)) > 0.97:
                return "sphere"
            # flat faced polyhedron
            uniq = len(np.unique(np.round(pos, 4), axis=0))
            if uniq <= 200:
                return "polyhedron"
        # no normals: low unique vertex count means polyhedron
        uniq = len(np.unique(np.round(pos, 4), axis=0))
        return "polyhedron" if uniq <= 32 else "sphere"
    # torus around Y
    if len(pos) >= 16:
        A = np.stack([rho, y, np.ones_like(rho)], axis=1)
        b = rho * rho + y * y
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            cx, cy = sol[0] * 0.5, sol[1] * 0.5
            rad2 = sol[2] + cx * cx + cy * cy
            if rad2 > 0:
                rr = np.sqrt((rho - cx) ** 2 + (y - cy) ** 2)
                if (float(rr.std() / max(rr.mean(), 1e-9)) < 0.05 and cx > 0 and
                        float(rho.std()) > 0.12 * max(float(rho.mean()), 1e-9) and
                        float(y.std()) > 1e-3 and len(ylevels) >= 4):
                    return "torus"
        except np.linalg.LinAlgError:
            pass
    return "other"


def parts_from_glb(blob):
    doc, bin_chunk = read_glb(blob)
    nodes = doc.get("nodes", [])
    meshes = doc.get("meshes", [])
    materials = doc.get("materials", [])
    scene = doc["scenes"][doc.get("scene", 0)]
    parts = []

    def visit(idx, parent):
        node = nodes[idx]
        world = parent @ node_local_matrix(node)
        if "mesh" in node:
            mesh = meshes[node["mesh"]]
            t, scale, rot = split_world_matrix(world)
            euler = matrix_to_euler_xyz(rot)
            for prim in mesh.get("primitives", []):
                attr = prim.get("attributes", {})
                if "POSITION" not in attr:
                    continue
                pos = accessor_array(doc, bin_chunk, attr["POSITION"])
                if pos.ndim == 1:
                    pos = pos.reshape(-1, 3)
                nrm = None
                if "NORMAL" in attr:
                    try:
                        nrm = accessor_array(doc, bin_chunk, attr["NORMAL"])
                        if nrm.ndim == 1:
                            nrm = nrm.reshape(-1, 3)
                        if len(nrm) != len(pos):
                            nrm = None
                    except Exception:
                        nrm = None
                lo = pos.min(axis=0)
                hi = pos.max(axis=0)
                ctr = (lo + hi) * 0.5
                ext = hi - lo
                shape = classify_shape_v2(pos, nrm)
                world_center = (world @ np.array([ctr[0], ctr[1], ctr[2], 1.0]))[:3]
                size = ext * np.abs(scale)
                mat = materials[prim["material"]] if "material" in prim and prim["material"] < len(materials) else {}
                pbr = mat.get("pbrMetallicRoughness", {})
                col_lin = np.asarray(pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0])[:3], dtype=np.float64)
                col = linear_to_srgb(col_lin)
                hexs = "".join("%02x" % int(round(float(v) * 255)) for v in col)
                parts.append({
                    "shape": shape,
                    "params": {},
                    "pos": np.asarray(world_center, dtype=np.float64),
                    "size": np.asarray(size, dtype=np.float64),
                    "rot": euler,
                    "color": col,
                    "color_hex": hexs,
                    "metal": float(pbr.get("metallicFactor", 1.0)),
                    "rough": float(pbr.get("roughnessFactor", 1.0)),
                    "mat_type": "",
                })
        for ch in node.get("children", []):
            visit(ch, world)

    for idx in scene.get("nodes", []):
        visit(idx, np.eye(4))
    return parts


# ---------------------------------------------------------------------------
# Scene fields
# ---------------------------------------------------------------------------
NUM_RE = r"-?(?:\d+(?:\.\d+)?|\.\d+)"


def _numbers(text):
    return [float(v) for v in re.findall(NUM_RE, text)]


def _parse_color_arg(arg):
    arg = arg.strip()
    m = re.match(r"0x([0-9a-fA-F]{6})", arg)
    if m:
        return hex_to_rgb(m.group(1))
    m = re.match(r"#([0-9a-fA-F]{6})", arg)
    if m:
        return hex_to_rgb(m.group(1))
    return None


def parse_camera_lights_regex(code):
    out = {
        "bg": np.array([0.12, 0.12, 0.14]),
        "cam_pos": np.array([3.0, 2.0, 5.0]),
        "cam_target": np.array([0.0, 0.7, 0.0]),
        "fov": 45.0,
        "dir_pos": np.array([4.0, 8.0, 6.0]),
        "dir_color": np.array([1.0, 1.0, 1.0]),
        "dir_int": 1.0,
        "amb_color": np.array([1.0, 1.0, 1.0]),
        "amb_int": 0.5,
        "camera_found": False,
        "light_found": False,
        "bg_found": False,
    }
    m = re.search(r"PerspectiveCamera\s*\(\s*([0-9.]+)", code)
    if m:
        out["fov"] = float(m.group(1))
        out["camera_found"] = True
    m = re.search(r"camera\.position\.set\s*\(\s*([^)]+)\)", code)
    if m:
        vals = _numbers(m.group(1))
        if len(vals) >= 3:
            out["cam_pos"] = np.array(vals[:3])
            out["camera_found"] = True
    else:
        comp = {}
        for axis in "xyz":
            mm = re.search(r"camera\.position\." + axis + r"\s*=\s*(-?[0-9.]+)", code)
            if mm:
                comp[axis] = float(mm.group(1))
        if len(comp) == 3:
            out["cam_pos"] = np.array([comp["x"], comp["y"], comp["z"]])
            out["camera_found"] = True
    m = re.search(r"(?:controls\.[a-z]+|controls\.target|camera\.lookAt)\.set\s*\(\s*([^)]+)\)", code)
    if not m:
        m = re.search(r"camera\.lookAt\s*\(\s*([^)]+)\)", code)
    if m:
        vals = _numbers(m.group(1))
        if len(vals) >= 3:
            out["cam_target"] = np.array(vals[:3])
    else:
        m = re.search(r"controls\.target\s*=\s*new\s+THREE\.Vector3\s*\(\s*([^)]+)\)", code)
        if m:
            vals = _numbers(m.group(1))
            if len(vals) >= 3:
                out["cam_target"] = np.array(vals[:3])
    m = re.search(r"DirectionalLight\s*\(\s*([^,)]+)\s*(?:,\s*([0-9.]+))?", code)
    if m:
        c = _parse_color_arg(m.group(1))
        if c is not None:
            out["dir_color"] = c
        if m.group(2):
            out["dir_int"] = float(m.group(2))
        out["light_found"] = True
    m = re.search(r"DirectionalLight\s*\([^)]*\)[\s\S]{0,600}?\.position\.set\s*\(\s*([^)]+)\)", code)
    if m:
        vals = _numbers(m.group(1))
        if len(vals) >= 3:
            out["dir_pos"] = np.array(vals[:3])
    else:
        m = re.search(r"directional\w*\.position\.set\s*\(\s*([^)]+)\)", code, re.I)
        if m:
            vals = _numbers(m.group(1))
            if len(vals) >= 3:
                out["dir_pos"] = np.array(vals[:3])
    m = re.search(r"(?:AmbientLight|HemisphereLight)\s*\(\s*([^,)]+)\s*(?:,\s*([^,)]+))?\s*(?:,\s*([0-9.]+))?", code)
    if m:
        c = _parse_color_arg(m.group(1))
        if c is not None:
            out["amb_color"] = c
        intensities = [g for g in (m.group(2), m.group(3)) if g and re.fullmatch(r"\s*[0-9.]+\s*", g)]
        if intensities:
            out["amb_int"] = float(intensities[-1].strip())
        out["light_found"] = True
    m = re.search(r"scene\.background\s*=\s*new\s+THREE\.Color\s*\(\s*([^)]+)\)", code)
    if m:
        c = _parse_color_arg(m.group(1))
        if c is not None:
            out["bg"] = c
            out["bg_found"] = True
    else:
        m = re.search(r"setClearColor\s*\(\s*([^,)]+)", code)
        if m:
            c = _parse_color_arg(m.group(1))
            if c is not None:
                out["bg"] = c
                out["bg_found"] = True
    return out


def scene_fields_from(code, dump):
    sf = parse_camera_lights_regex(code)
    if dump:
        cam = dump.get("camera")
        if cam and cam.get("fov") and cam.get("pos"):
            sf["cam_pos"] = np.asarray(cam["pos"], dtype=np.float64)
            sf["fov"] = float(cam["fov"])
            sf["camera_found"] = True
        bg = dump.get("background")
        if bg:
            sf["bg"] = hex_to_rgb(bg)
            sf["bg_found"] = True
        lights = dump.get("sceneLights", [])
        dirs = [l for l in lights if l.get("type") == "DirectionalLight"]
        if dirs:
            d = max(dirs, key=lambda l: float(l.get("intensity", 1.0)))
            sf["dir_pos"] = np.asarray(d.get("pos", sf["dir_pos"]), dtype=np.float64)
            sf["dir_color"] = hex_to_rgb(d.get("color", "ffffff"))
            sf["dir_int"] = float(d.get("intensity", 1.0))
            sf["light_found"] = True
        ambs = [l for l in lights if l.get("type") in ("AmbientLight", "HemisphereLight")]
        if ambs:
            a = max(ambs, key=lambda l: float(l.get("intensity", 1.0)))
            sf["amb_color"] = hex_to_rgb(a.get("color", "ffffff"))
            sf["amb_int"] = float(a.get("intensity", 0.5))
            sf["light_found"] = True
    return sf


def build_target(parts, sf):
    """Aggregate, normalize into canonical frame, select/sort 12 slots, vectorize."""
    # asset AABB over original parts (using rotated boxes)
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for p in parts:
        a, b = aabb_of_part(p["pos"], p["size"], p["rot"])
        lo = np.minimum(lo, a)
        hi = np.maximum(hi, b)
    if not np.isfinite(lo).all():
        lo = np.zeros(3)
        hi = np.ones(3)
    ext = hi - lo
    max_ext = float(ext.max())
    scale = 1.0 / max_ext if max_ext > 1e-9 else 1.0
    origin = np.array([(lo[0] + hi[0]) * 0.5, lo[1], (lo[2] + hi[2]) * 0.5])
    # normalized scene
    cam_pos = (sf["cam_pos"] - origin) * scale
    cam_target = (sf["cam_target"] - origin) * scale
    cam_dir = cam_pos - cam_target
    dist = float(np.linalg.norm(cam_dir))
    if dist < 1e-6:
        cam_dir = np.array([0.0, 0.0, 1.0])
        dist = 1.0
    az = math.atan2(cam_dir[0], cam_dir[2])
    el = math.asin(max(-1.0, min(1.0, cam_dir[1] / dist)))
    dirv = np.asarray(sf["dir_pos"], dtype=np.float64)
    dn = float(np.linalg.norm(dirv))
    dirv = dirv / dn if dn > 1e-6 else np.array([0.0, 1.0, 0.0])
    # aggregate repeated primitives, then normalize each part
    agg = aggregate_parts(parts)
    for p in agg:
        p["pos"] = (p["pos"] - origin) * scale
        p["size"] = p["size"] * scale
        p["vol"] = float(np.prod(np.maximum(p["size"], 0.0)))
    agg = [p for p in agg if p["vol"] > 1e-12]
    # keep the 12 largest parts by AABB volume, then sort top-to-bottom
    kept = sorted(agg, key=lambda p: -p["vol"])[:N_OBJECTS]
    kept.sort(key=lambda p: (-float(p["pos"][1]), float(p["pos"][0]), float(p["pos"][2])))

    target = np.zeros(TARGET_DIM, dtype=np.float32)
    o = 0
    for i in range(N_OBJECTS):
        slot = target[o:o + OBJ_DIM]
        o += OBJ_DIM
        if i >= len(kept):
            continue
        p = kept[i]
        k = 0
        slot[k] = 1.0
        k += 1
        ti = SHAPE_TYPES.index(p["shape"]) if p["shape"] in SHAPE_TYPES else SHAPE_TYPES.index("other")
        slot[k + ti] = 1.0
        k += len(SHAPE_TYPES)
        slot[k:k + 3] = p["pos"]
        k += 3
        slot[k:k + 3] = p["size"]
        k += 3
        slot[k:k + 3] = p["rot"]
        k += 3
        slot[k:k + 3] = np.clip(p["color"], 0.0, 1.0)
        k += 3
        slot[k] = np.clip(p["metal"], 0.0, 1.0)
        k += 1
        slot[k] = np.clip(p["rough"], 0.0, 1.0)
    scene_vec = np.concatenate([
        sf["bg"],
        [az, el, dist, sf["fov"]],
        cam_target,
        dirv,
        sf["dir_color"], [sf["dir_int"]],
        sf["amb_color"], [sf["amb_int"]],
    ]).astype(np.float32)
    target[o:o + SCENE_DIM] = scene_vec
    return target, kept


def load_config(data_dir, name, splits):
    rows = {}
    for split in splits:
        files = sorted(f for f in os.listdir(os.path.join(data_dir, name))
                       if f.startswith(split + "-") and f.endswith(".parquet") and
                       os.path.getsize(os.path.join(data_dir, name, f)) > 1000)
        for fn in files:
            table = pq.read_table(os.path.join(data_dir, name, fn))
            for row in table.to_pylist():
                rows.setdefault(split, []).append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--code-dumps", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--previews-dir")
    ap.add_argument("--splits", default="train,validation")
    args = ap.parse_args()
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    conv = load_config(args.data_dir, "data", splits)
    meshes = load_config(args.data_dir, "meshes", splits)
    previews = load_config(args.data_dir, "previews", splits)
    dumps = {}
    for path in [p.strip() for p in args.code_dumps.split(",") if p.strip()]:
        if not os.path.exists(path):
            print("missing code dump file", path)
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("error") is None and row.get("dump"):
                    dumps[row["id"]] = row["dump"]
    mesh_by_id = {}
    for split in splits:
        for row in meshes.get(split, []):
            mesh_by_id[row["id"]] = row["mesh"]["bytes"]
    prev_by_id = {}
    for split in splits:
        for row in previews.get(split, []):
            prev_by_id[row["id"]] = row
    ids, prompts, domains, targets, split_ids = [], [], [], [], []
    stats = {
        "camera": 0, "light": 0, "bg": 0, "total": 0,
        "shapes": {k: 0 for k in SHAPE_TYPES}, "parts": 0, "kept": 0,
        "code_examples": 0, "glb_fallback": 0, "aggregated_parts": 0,
        "slot_shape": {k: 0 for k in SHAPE_TYPES}, "slot_present": 0,
        "params_unmapped": 0,
    }
    missing_mesh = 0
    previews_written = 0
    for split in splits:
        for row in conv.get(split, []):
            rid = row["id"]
            blob = mesh_by_id.get(rid)
            if blob is None:
                missing_mesh += 1
                continue
            code = ""
            user = ""
            for m in row["messages"]:
                if m["role"] == "user" and not user:
                    user = m["content"] or ""
                if m["role"] == "assistant" and not code:
                    code = m["content"] or ""
            dump = dumps.get(rid)
            if dump is not None:
                parts = parts_from_dump(dump)
                stats["code_examples"] += 1
            else:
                parts = parts_from_glb(blob)
                stats["glb_fallback"] += 1
            sf = scene_fields_from(code, dump)
            tgt, kept = build_target(parts, sf)
            ids.append(rid)
            prompts.append(user)
            domains.append(row.get("domain", ""))
            targets.append(tgt)
            split_ids.append(split)
            stats["total"] += 1
            stats["camera"] += int(sf["camera_found"])
            stats["light"] += int(sf["light_found"])
            stats["bg"] += int(sf["bg_found"])
            stats["parts"] += len(parts)
            stats["kept"] += len(kept)
            stats["slot_present"] += len(kept)
            stats["aggregated_parts"] += sum(1 for p in kept if "group_count" in p)
            for p in parts:
                stats["shapes"][p["shape"]] += 1
            for p in kept:
                stats["slot_shape"][p["shape"]] += 1
            if args.previews_dir and rid in prev_by_id:
                img = prev_by_id[rid]["image"]
                path = img.get("path") if isinstance(img, dict) else None
                ext = os.path.splitext(path)[1] if path else ".png"
                pdir = os.path.join(args.previews_dir, split)
                os.makedirs(pdir, exist_ok=True)
                outp = os.path.join(pdir, rid + ext)
                if not os.path.exists(outp):
                    with open(outp, "wb") as f:
                        f.write(img["bytes"])
                previews_written += 1
    print("missing mesh", missing_mesh, "previews", previews_written)
    print("stats", json.dumps(stats))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        ids=np.asarray(ids),
        splits=np.asarray(split_ids),
        prompts=np.asarray(prompts),
        domains=np.asarray(domains),
        targets=np.asarray(targets, dtype=np.float32),
        n_objects=np.asarray([N_OBJECTS], dtype=np.int32),
        shape_types=np.asarray(SHAPE_TYPES),
    )
    meta = {
        "schema_version": 2,
        "n_objects": N_OBJECTS,
        "per_object": PER_OBJECT,
        "obj_dim": OBJ_DIM,
        "obj_cont_dim": OBJ_CONT_DIM,
        "scene_dim": SCENE_DIM,
        "target_dim": TARGET_DIM,
        "shape_types": SHAPE_TYPES,
        "frame": "x/z centered on asset AABB, base y=0, max AABB extent=1",
        "slot_order": "top-to-bottom by world y center",
        "aggregation": "groups of >=3 identical (shape,params,color,material) primitives merged to union AABB",
        "stats": stats,
        "examples": len(ids),
    }
    with open(os.path.splitext(args.out)[0] + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote", args.out, "targets", len(ids), "dim", TARGET_DIM)


if __name__ == "__main__":
    main()
