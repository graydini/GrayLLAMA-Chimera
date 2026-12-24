#!/usr/bin/env python3
"""Collect one-pass mean-pooled hidden states for dataset preview screenshots.

Each preview image is downscaled to at most 448 pixels on its long side and
sent to llama-server /embeddings as an image-only user message.  The returned
2560-d pooled vector is the input the three.js scene head sees for an image.
"""
import argparse
import base64
import concurrent.futures
import io
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image


def post_json(url, body, timeout=600):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def encode_image(path, max_side, quality):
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


def save(path, ids, splits, vectors, width, image_size):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(
        path,
        ids=np.asarray(ids),
        splits=np.asarray(splits),
        mean_pool=np.asarray(vectors, dtype=np.float32),
        width=np.asarray([width], dtype=np.int32),
        image_size=np.asarray([image_size], dtype=np.int32),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--image-size", type=int, default=448)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    base = args.url.rstrip("/")

    sc = np.load(args.scenes, allow_pickle=True)
    ids = [str(x) for x in sc["ids"]]
    splits = [str(x) for x in sc["splits"]]
    if args.limit > 0:
        ids = ids[:args.limit]
        splits = splits[:args.limit]
    paths = []
    for item_id, split in zip(ids, splits):
        p = os.path.join(args.data_dir, "previews-by-id", split, item_id + ".png")
        if not os.path.exists(p):
            raise SystemExit("missing preview: " + p)
        paths.append(p)

    done_ids = []
    done_splits = []
    done_vecs = []
    width = 2560
    if os.path.exists(args.out):
        prev = np.load(args.out, allow_pickle=True)
        prev_ids = [str(x) for x in prev["ids"]]
        if prev_ids and prev_ids == ids[:len(prev_ids)]:
            done_ids = prev_ids
            done_splits = [str(x) for x in prev["splits"]]
            done_vecs = [prev["mean_pool"][i].astype(np.float32) for i in range(len(prev_ids))]
            width = int(prev["width"][0])
            print("resuming at %d/%d" % (len(done_ids), len(ids)), flush=True)
    start = len(done_ids)
    t0 = time.time()
    chunks = []
    for s in range(start, len(ids), args.batch):
        chunks.append((s, ids[s:s + args.batch], splits[s:s + args.batch], paths[s:s + args.batch]))

    def fetch(chunk):
        s, b_ids, b_splits, b_paths = chunk
        msgs = [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": encode_image(p, args.image_size, args.quality)}}]}
            for p in b_paths
        ]
        last_err = None
        for attempt in range(3):
            try:
                out = post_json(base + "/embeddings", {"model": args.model, "input": msgs})
                if isinstance(out, list) and len(out) == len(b_ids):
                    return b_ids, b_splits, out
                last_err = "unexpected /embeddings response: " + str(out)[:300]
            except Exception as e:
                last_err = e
            time.sleep(2 + attempt * 3)
        raise RuntimeError("embeddings failed for batch at %d: %r" % (s, last_err))

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for wave_start in range(0, len(chunks), 256):
            wave = chunks[wave_start:wave_start + 256]
            for b_ids, b_splits, out in ex.map(fetch, wave):
                for item in out:
                    emb = np.asarray(item["embedding"], dtype=np.float32)
                    if emb.ndim == 2:
                        emb = emb.mean(axis=0)
                    emb = emb.reshape(-1)
                    if emb.shape[0] != width:
                        raise SystemExit("width changed: %d != %d" % (emb.shape[0], width))
                    done_vecs.append(emb)
                done_ids.extend(b_ids)
                done_splits.extend(b_splits)
                if len(done_ids) % 256 < args.batch or len(done_ids) == len(ids):
                    save(args.out, done_ids, done_splits, done_vecs, width, args.image_size)
                elapsed = time.time() - t0
                if len(done_ids) % 32 == 0 or len(done_ids) == len(ids):
                    print("collected %d/%d (%.1fs, %.2f img/s)" % (len(done_ids), len(ids), elapsed, (len(done_ids) - start) / max(elapsed, 1e-6)), flush=True)
    save(args.out, done_ids, done_splits, done_vecs, width, args.image_size)
    print("wrote %s: %d images, width %d" % (args.out, len(done_ids), width))


if __name__ == "__main__":
    main()
