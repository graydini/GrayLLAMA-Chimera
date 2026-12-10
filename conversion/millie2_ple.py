#!/usr/bin/env python3
"""Build the Millie 2 PLE n-gram table into row-aligned 32-element ternary blocks.

Release layout per shard (tools/millie2/vulkan/PackedReference.hpp):
  4096-element superblock, 802 bytes = fp16 d + 32 int8 group scales + 32 x 24 B
  payload (16 B nonzero mask LSB-first, 8 B sign bits indexed by nonzero rank).

Output: block_tq_millie2p, 32 elements / 10 bytes = fp16 scale + 8 B of 2-bit codes
(0 = zero, 1 = +1, 2 = -1), scale = fp16(d * int8 group scale).
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import millie2_container as M

SHARDS = [f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight" for i in range(128)]
OUT_BIN = "/home/user/models/Millie-2-Ternary/tensors_ple.bin"
OUT_IDX = "/home/user/models/Millie-2-Ternary/tensors_ple.json"

SUPER = np.dtype([("d", "<f2"), ("sc", "i1", (32,)), ("pl", "u1", (768,))])
SUPER_ELEMS = 4096
CHUNK = 1024


def shard_blocks(buf, remaining):
    nsup = min(len(buf) // 802, (remaining + SUPER_ELEMS - 1) // SUPER_ELEMS)
    src = np.frombuffer(buf, dtype=SUPER, count=nsup)
    out = []
    for start in range(0, nsup, CHUNK):
        s = src[start:start + CHUNK]
        n = len(s)
        d = s["d"].astype(np.float32)
        sc = s["sc"].astype(np.int8).astype(np.float32)
        pl = s["pl"].reshape(n, 32, 24)
        mask = np.unpackbits(pl[:, :, :16], axis=2, bitorder="little")       # (n,32,128)
        signs = np.unpackbits(pl[:, :, 16:24], axis=2, bitorder="little")     # (n,32,64)
        rank = np.cumsum(mask, axis=2, dtype=np.int16) - 1
        sb = np.take_along_axis(signs, np.clip(rank, 0, 63), axis=2)
        val = (mask.astype(np.int8) * (2 * sb.astype(np.int8) - 1)).reshape(-1, 32)
        nb = len(val)
        scale = np.repeat(np.float16(d[:, None] * sc), 4, axis=1).reshape(-1)[:nb]
        codes = np.where(val > 0, 1, np.where(val < 0, 2, 0)).astype(np.uint8)
        packed = (codes.reshape(nb, 8, 4) * np.array([1, 4, 16, 64], dtype=np.uint8)).sum(axis=2).astype(np.uint8)
        blk = np.empty(nb, dtype=np.dtype([("d", "<f2"), ("qs", "u1", (8,))]))
        blk["d"] = scale
        blk["qs"] = packed
        out.append(blk.view(np.uint8).reshape(-1))
    res = np.concatenate(out) if out else np.zeros(0, np.uint8)
    return res[: (remaining // 32) * 10]


def main():
    src = M.Source(M.SRC)
    rows = 0
    t0 = time.time()
    with open(OUT_BIN, "wb") as fb:
        for i, name in enumerate(SHARDS):
            e = M.TENSORS[name]
            n_el = e["logical_shape"][0] * e["logical_shape"][1]
            raw = shard_blocks(src.array(name), n_el)
            assert len(raw) == n_el // 32 * 10, (i, len(raw), n_el)
            fb.write(raw)
            rows += e["logical_shape"][0]
            print(f"shard {i}: {len(raw)/1e9:.3f} GB, rows={rows}, {time.time()-t0:.0f}s", flush=True)
    rec = {"name": "per_layer_token_embd.weight", "shape": [160, rows],
           "dtype": 62, "offset": 0, "nbytes": os.path.getsize(OUT_BIN)}
    with open(OUT_IDX, "w") as f:
        json.dump(rec, f)
    print("wrote", OUT_BIN, os.path.getsize(OUT_BIN), "rows", rows)


if __name__ == "__main__":
    main()
