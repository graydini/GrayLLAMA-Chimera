#!/usr/bin/env python3
"""Execute the dataset's standalone three.js pages in headless Chrome and dump
the exact geometry primitives, world transforms and materials of the exported
asset root.

Each example HTML imports three@0.160.0 via an importmap from a CDN.  We rewrite
the importmap to a local copy of three@0.160.0, stub WebGLRenderer/PMREMGenerator
so no GPU/WebGL context is needed, append a dump routine to the module script,
and read the JSON back from the DOM printed by `chrome --headless --dump-dom`.

The asset root is the variable passed to GLTFExporter.parse/parseAsync (found
in 3918/3918 examples); the dump traverses that root, so preview-stage props
(floor, background platform) are excluded like they are from the GLB export.

Usage:
  python tools/threejs/dump_code_primitives.py \
      --data-dir ~/threejs-data \
      --three-dir ~/threejs-data/three160/package \
      --out ~/threejs-data/code_dumps.jsonl \
      --splits validation --workers 12
"""
import argparse
import glob
import html
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

CHROME = "/opt/google/chrome/chrome"

STUB = """<script>
window.requestAnimationFrame = function(){return 0;};
window.cancelAnimationFrame = function(){};
window.addEventListener("error", function(e){
  var p=document.createElement("pre"); p.id="err_dump";
  p.textContent=String(e.message)+" @"+(e.filename||"")+":"+e.lineno;
  document.body.appendChild(p);
});
window.addEventListener("unhandledrejection", function(e){
  var p=document.createElement("pre"); p.id="err_dump";
  p.textContent="REJ "+String(e.reason); document.body.appendChild(p);
});
window.__FakeRenderer = class {
  constructor(){
    const t={domElement:document.createElement("canvas"), shadowMap:{},
      capabilities:{getMaxAnisotropy:()=>1,isWebGL2:true},
      info:{render:{}}, state:{}, extensions:{has:()=>false,get:()=>null},
      xr:{enabled:false,addEventListener:()=>{}}, debug:{checkShaderErrors:false}};
    return new Proxy(t,{get:(o,k)=> (k in o? o[k] : ()=>({})), set:(o,k,v)=>{o[k]=v;return true;}});
  }
};
window.__FakePMREM = class {
  constructor(){ return new Proxy({},{get:(o,k)=> ()=>({texture:{},dispose:()=>{}})}); }
};
</script>"""

DUMP = r"""
try {
let __root = (typeof __ROOTVAR__ !== "undefined") ? __ROOTVAR__ : null;
if (!__root) { try { __root = scene; } catch(e) { __root = null; } }
if (__root) {
  __root.updateMatrixWorld(true);
  const __out = {meshes:[], totalMeshes:0, sceneLights:[], camera:null, background:null};
  __root.traverse(o => {
    if (o.isMesh) {
      __out.totalMeshes++;
      const g = o.geometry || {};
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      const mat = mats[0] || {};
      const pos = new THREE.Vector3(), quat = new THREE.Quaternion(), scl = new THREE.Vector3();
      o.matrixWorld.decompose(pos, quat, scl);
      const eul = new THREE.Euler().setFromQuaternion(quat, "XYZ");
      if (!g.boundingBox) g.computeBoundingBox();
      const bb = g.boundingBox;
      const ctrLocal = bb ? bb.getCenter(new THREE.Vector3()) : new THREE.Vector3();
      const ext = bb ? bb.getSize(new THREE.Vector3()) : new THREE.Vector3();
      const ctrWorld = ctrLocal.clone().applyMatrix4(o.matrixWorld);
      const params = {};
      if (g.parameters) for (const k in g.parameters) {
        const v = g.parameters[k];
        if (typeof v === "number") params[k] = v;
      }
      const col = mat.color ? mat.color.getHexString() : "cccccc";
      __out.meshes.push({name: o.name || "", type: g.type || "BufferGeometry", params,
        pos: [ctrWorld.x, ctrWorld.y, ctrWorld.z], rot: [eul.x, eul.y, eul.z],
        size: [Math.abs(ext.x*scl.x), Math.abs(ext.y*scl.y), Math.abs(ext.z*scl.z)],
        color: col, metal: (mat.metalness!==undefined?mat.metalness:0),
        rough: (mat.roughness!==undefined?mat.roughness:1), matType: mat.type||""});
    }
  });
  try {
    if (typeof scene !== "undefined") {
      scene.traverse(o => {
        if (o.isLight) __out.sceneLights.push({type:o.type,
          color:o.color?o.color.getHexString():"ffffff", intensity:o.intensity,
          pos:[o.position.x,o.position.y,o.position.z]});
      });
      if (scene.background && scene.background.isColor) __out.background = scene.background.getHexString();
    }
    if (typeof camera !== "undefined" && camera) {
      __out.camera = {fov: camera.fov, pos: [camera.position.x,camera.position.y,camera.position.z]};
    }
  } catch(e) {}
  const __pre = document.createElement("pre");
  __pre.id = "scene_dump";
  __pre.textContent = JSON.stringify(__out);
  document.body.appendChild(__pre);
} else { document.title = "NODUMP"; }
} catch(e) {
  var p=document.createElement("pre"); p.id="err_dump"; p.textContent="DUMPERR "+e.stack;
  document.body.appendChild(p);
}
"""


def build_html(code, three_dir, root_var):
    for pat, rep in [
        ("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
         "file://" + three_dir + "/build/three.module.js"),
        ("https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/",
         "file://" + three_dir + "/examples/jsm/"),
        ("https://unpkg.com/three@0.160.0/build/three.module.js",
         "file://" + three_dir + "/build/three.module.js"),
        ("https://unpkg.com/three@0.160.0/examples/jsm/",
         "file://" + three_dir + "/examples/jsm/"),
    ]:
        code = code.replace(pat, rep)
    code = code.replace("new THREE.WebGLRenderer", "new window.__FakeRenderer")
    code = code.replace("new THREE.PMREMGenerator", "new window.__FakePMREM")
    if "</head>" in code:
        code = code.replace("</head>", STUB + "</head>", 1)
    else:
        code = STUB + code
    dump = DUMP.replace("__ROOTVAR__", root_var)
    idx = code.rfind("</script>")
    if idx < 0:
        code = code + dump
    else:
        code = code[:idx] + dump + code[idx:]
    return code


def run_one(job):
    rid, split, domain, title, code, three_dir = job
    m = re.search(r"(?:parseAsync|parse)\s*\(\s*([A-Za-z_$][\w$]*)", code)
    root_var = m.group(1) if m else "scene"
    page = build_html(code, three_dir, root_var)
    tmpd = tempfile.mkdtemp(prefix="tjs_")
    try:
        path = os.path.join(tmpd, rid + ".html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(page)
        profile = os.path.join(tmpd, "profile")
        cmd = [CHROME, "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
               "--disable-gpu", "--allow-file-access-from-files", "--hide-scrollbars",
               "--user-data-dir=" + profile, "--virtual-time-budget=4000",
               "--dump-dom", "file://" + path]
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=45)
        except subprocess.TimeoutExpired:
            return {"id": rid, "split": split, "domain": domain, "title": title,
                    "root": root_var, "error": "timeout", "dump": None}
        out = res.stdout.decode("utf-8", "ignore")
        mm = re.search(r'<pre id="scene_dump">(.*?)</pre>', out, re.S)
        if mm:
            try:
                dump = json.loads(html.unescape(mm.group(1)))
                return {"id": rid, "split": split, "domain": domain, "title": title,
                        "root": root_var, "error": None, "dump": dump}
            except Exception as exc:
                return {"id": rid, "split": split, "domain": domain, "title": title,
                        "root": root_var, "error": "bad json: %s" % exc, "dump": None}
        errs = re.findall(r'<pre id="err_dump">(.*?)</pre>', out, re.S)
        err = "; ".join(html.unescape(e)[:400] for e in errs) or "no dump pre"
        return {"id": rid, "split": split, "domain": domain, "title": title,
                "root": root_var, "error": err[:600], "dump": None}
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


def load_jobs(data_dir, three_dir, splits):
    import pyarrow.parquet as pq
    jobs = []
    for split in splits:
        for p in sorted(glob.glob(os.path.join(data_dir, "data", split + "-*.parquet"))):
            if os.path.getsize(p) < 1000:
                continue
            for row in pq.read_table(p).to_pylist():
                code = ""
                for m in row["messages"]:
                    if m["role"] == "assistant":
                        code = m["content"] or ""
                        break
                jobs.append((row["id"], split, row.get("domain", ""),
                             row.get("title", ""), code, three_dir))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--three-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,validation")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    jobs = load_jobs(args.data_dir, args.three_dir, splits)
    if args.limit:
        jobs = jobs[:args.limit]
    print("jobs", len(jobs), "workers", args.workers, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t0 = time.time()
    ok = 0
    fail = 0
    with open(args.out, "w", encoding="utf-8") as f, mp.Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run_one, jobs, chunksize=4)):
            f.write(json.dumps(res) + "\n")
            if res["error"] is None and res["dump"]:
                ok += 1
            else:
                fail += 1
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                f.flush()
                print("%d/%d ok %d fail %d (%.0fs)" % (i + 1, len(jobs), ok, fail, time.time() - t0), flush=True)
    print("done ok", ok, "fail", fail)


if __name__ == "__main__":
    main()
