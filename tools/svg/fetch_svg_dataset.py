#!/usr/bin/env python3
"""Download a subset of SVGX-Core-250k (SVG code + captions + PNG preview)
into the local svg-data layout used by the SVG scene head:
  previews-by-id/{train,validation}/<id>.png
  svg-items.npz (ids, splits, prompts, names, sources, svg_code)
"""
import argparse
import os

import numpy as np
from datasets import load_dataset
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="xingxm/SVGX-Core-250k")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=6000)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--image-size", type=int, default=448)
    args = ap.parse_args()
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    ids, splits, prompts, names, sources, svgs = [], [], [], [], [], []
    os.makedirs(args.out_dir, exist_ok=True)
    n_val = int(round(args.limit * args.val_frac))
    it = iter(ds)
    count = 0
    while count < args.limit:
        try:
            r = next(it)
        except StopIteration:
            break
        svg = r.get("svg_code") or r.get("svg")
        name = (r.get("name") or "").strip()
        caption = (r.get("qwen_caption") or r.get("blip_caption") or name).strip()
        if not svg or not caption:
            continue
        uid = str(r.get("uuid") or ("svg-%06d" % count))
        iid = "svg-%06d" % count
        split = "validation" if count < n_val else "train"
        pdir = os.path.join(args.out_dir, "previews-by-id", split)
        os.makedirs(pdir, exist_ok=True)
        im = r["image"].convert("RGB")
        if max(im.size) != args.image_size:
            im = im.resize((args.image_size, args.image_size), Image.BICUBIC)
        im.save(os.path.join(pdir, iid + ".png"))
        ids.append(iid)
        splits.append(split)
        prompts.append("Create an SVG of %s." % (name if name else caption))
        names.append(name)
        sources.append(str(r.get("source") or ""))
        svgs.append(str(svg))
        count += 1
        if count % 200 == 0:
            print("fetched %d/%d" % (count, args.limit), flush=True)
    np.savez(
        os.path.join(args.out_dir, "svg-items.npz"),
        ids=np.asarray(ids, dtype=object),
        splits=np.asarray(splits, dtype=object),
        prompts=np.asarray(prompts, dtype=object),
        names=np.asarray(names, dtype=object),
        sources=np.asarray(sources, dtype=object),
        svg=np.asarray(svgs, dtype=object),
    )
    print("wrote %s: %d items (%d validation)" % (
        os.path.join(args.out_dir, "svg-items.npz"), len(ids),
        sum(1 for s in splits if s == "validation")))


if __name__ == "__main__":
    main()
