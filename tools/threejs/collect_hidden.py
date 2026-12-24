#!/usr/bin/env python3
"""Collect one-pass hidden states for the three.js reaction dataset.

Sends every prompt in scenes.npz through the Qwen3.5-4B-3D-Coder backbone once
(via llama-server /embeddings with pooling=none) and stores the per-prompt
token hidden rows plus the last-token and mean-pooled vectors used by the head.

The server must be the same model the head will be served on and must run with
--embeddings (pooling none is selected per request).

Usage:
  python tools/threejs/collect_hidden.py --url http://127.0.0.1:9931 \
      --model Qwen3.5-4B-3D-Coder.Q4_K_M \
      --scenes ~/threejs-data/scenes.npz \
      --out ~/threejs-data/hidden.npz --batch 16
"""
import argparse
import json
import os
import urllib.request

import numpy as np


def post_json(url, body, timeout=600):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    base = args.url.rstrip("/")
    d = np.load(args.scenes, allow_pickle=True)
    ids = [str(x) for x in d["ids"]]
    prompts = [str(x) for x in d["prompts"]]
    n = len(prompts)
    flat = []
    lengths = []
    token_ids = []
    width = None
    last_pool = []
    mean_pool = []
    for start in range(0, n, args.batch):
        batch = prompts[start:start + args.batch]
        res = post_json(base + "/embeddings", {"model": args.model, "input": batch, "pooling": "none"})
        if not isinstance(res, list) or len(res) != len(batch):
            raise SystemExit("unexpected /embeddings response")
        for prompt, item in zip(batch, res):
            rows = np.asarray(item["embedding"], dtype=np.float32)
            if rows.ndim != 2:
                raise SystemExit("embedding rows not 2d for %r" % prompt)
            if width is None:
                width = int(rows.shape[1])
            elif rows.shape[1] != width:
                raise SystemExit("width changed")
            flat.append(rows)
            lengths.append(rows.shape[0])
            last_pool.append(rows[-1])
            mean_pool.append(rows.mean(axis=0))
            tok = post_json(base + "/tokenize", {"model": args.model, "content": prompt, "add_special": True, "parse_special": True})
            token_ids.extend([int(t["id"] if isinstance(t, dict) else t) for t in tok["tokens"]])
        print("collected %d/%d" % (min(start + len(batch), n), n), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        ids=np.asarray(ids),
        prompts=np.asarray(prompts),
        lengths=np.asarray(lengths, dtype=np.int32),
        token_ids=np.asarray(token_ids, dtype=np.int32),
        width=np.asarray([width], dtype=np.int32),
        last_pool=np.asarray(last_pool, dtype=np.float32),
        mean_pool=np.asarray(mean_pool, dtype=np.float32),
        hidden=np.concatenate(flat, axis=0),
    )
    print("wrote %s: %d prompts, %d tokens, width %d" % (args.out, n, sum(lengths), width))


if __name__ == "__main__":
    main()
