#!/usr/bin/env python3
"""Sweep SVG prototype-head retrieval settings offline (text or image hidden)."""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def load_preview_feats(previews_dir, splits, ids):
    n = len(ids)
    feats = np.zeros((n, 24 * 18 * 3), dtype=np.float32)
    for i, (split, iid) in enumerate(zip(splits, ids)):
        p = os.path.join(previews_dir, split, iid + ".png")
        if os.path.exists(p):
            im = Image.open(p).convert("RGB").resize((24, 18), Image.BILINEAR)
            feats[i] = np.asarray(im, dtype=np.float32).reshape(-1) / 255.0
    return feats


def metrics_for(sel, va, feats, names, sources):
    idx = sel
    v_img, r_img = feats[va], feats[idx]
    img_mae = float(np.abs(v_img - r_img).mean())
    ca = v_img - v_img.mean(1, keepdims=True)
    cb = r_img - r_img.mean(1, keepdims=True)
    img_cos = float(((ca * cb).sum(1) / (np.linalg.norm(ca, axis=1) *
                                         np.linalg.norm(cb, axis=1) + 1e-8)).mean())
    wset = [set(n.lower().split()) for n in names]
    tok = float(np.mean([
        len(wset[va[i]] & wset[sel[i]]) / max(len(wset[va[i]]), 1)
        for i in range(len(va))]))
    exact = float(np.mean([names[va[i]] == names[sel[i]] for i in range(len(va))]))
    dom = float(np.mean([sources[va[i]] == sources[sel[i]] for i in range(len(va))]))
    return {"img_mae": img_mae, "cos": img_cos, "tok": tok, "exact": exact, "dom": dom}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--previews-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="text")
    ap.add_argument("--kmax", type=int, default=128)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))

    it = np.load(args.items, allow_pickle=True)
    hi = np.load(args.hidden, allow_pickle=True)
    ids = [str(x) for x in it["ids"]]
    hid_ids = [str(x) for x in hi["ids"]]
    idx = {h: i for i, h in enumerate(hid_ids)}
    order = np.array([idx[i] for i in ids])
    X = hi["mean_pool"][order].astype(np.float32)
    splits = np.asarray([str(s) for s in it["splits"]])
    names = [str(x) for x in it["names"]]
    sources = [str(x) for x in it["sources"]]
    tr = np.where(splits == "train")[0]
    va = np.where(splits == "validation")[0]

    uniq = sorted(set(sources))
    y = np.array([uniq.index(s) for s in sources], dtype=np.int64)
    in_mean = X[tr].mean(0).astype(np.float32)
    in_std = np.maximum(X[tr].std(0), 1e-4).astype(np.float32)
    Xs = (X - in_mean) / in_std

    torch.manual_seed(0)
    clf = nn.Linear(X.shape[1], len(uniq))
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=0.01)
    Xtr = torch.from_numpy(Xs[tr]); ytr = torch.from_numpy(y[tr])
    for ep in range(20):
        perm = torch.randperm(len(tr))
        for s in range(0, len(tr), 128):
            b = perm[s:s + 128]
            loss = F.cross_entropy(clf(Xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    with torch.no_grad():
        probs = torch.softmax(clf(torch.from_numpy(Xs)), dim=1).numpy().astype(np.float32)

    feats = load_preview_feats(args.previews_dir, splits, ids)
    fn = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    Ytr = feats[tr].astype(np.float64)
    ymu = Ytr.mean(0); Yc = Ytr - ymu
    cov = (Yc.T @ Yc) / max(len(tr) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    oy = np.argsort(vals)[::-1][:args.kmax]
    Wt = vecs[:, oy]
    t_std = np.sqrt(np.maximum(vals[oy], 1e-6))
    Z = ((feats.astype(np.float64) - ymu) @ Wt) / t_std
    A = np.concatenate([Xs[tr].astype(np.float64), np.ones((len(tr), 1))], axis=1)
    Av = np.concatenate([Xs.astype(np.float64), np.ones((len(Xs), 1))], axis=1)
    AtA = A.T @ A
    AtZ = A.T @ Z[tr]
    # raw hidden standardized cosine
    Xh = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)

    proto = tr
    dom_sim = (probs[va] @ probs[proto].T).astype(np.float32)
    raw_sim = (Xh[va] @ Xh[proto].T).astype(np.float32)
    rows = []
    for alpha in (100.0, 300.0, 1000.0, 3000.0):
        reg = np.eye(A.shape[1]) * alpha
        reg[-1, -1] = 0.0
        Wr = np.linalg.solve(AtA + reg, AtZ).astype(np.float32)
        for k in (16, 32, 48, 64, 96, 128):
            P = Wr[:-1, :k].T.copy()
            pb = Wr[-1, :k].copy()
            Xp = Av @ np.concatenate([Wr[:-1, :k], Wr[-1:, :k]], axis=0)
            Xpn = Xp / (np.linalg.norm(Xp, axis=1, keepdims=True) + 1e-9)
            pe = Xpn[proto]
            rid_sim = (Xpn[va] @ pe.T).astype(np.float32)
            for dw in (0.0, 0.5, 1.0, 2.0):
                for wr in (0.0, 0.25, 0.5, 1.0):
                    score = rid_sim + dw * dom_sim + wr * raw_sim
                    sel = proto[score.argmax(1)]
                    m = metrics_for(sel, va, feats, names, sources)
                    m.update({"tag": args.tag, "alpha": alpha, "k": k, "dw": dw, "w_raw": wr})
                    rows.append(m)
                    print(m["tag"], "a=%g k=%d dw=%.1f wr=%.2f cos=%.4f mae=%.4f tok=%.4f ex=%.4f dom=%.4f" % (
                        alpha, k, dw, wr, m["cos"], m["img_mae"], m["tok"], m["exact"], m["dom"]), flush=True)
    rows.sort(key=lambda r: -r["cos"])
    with open(args.out, "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    print("best:", json.dumps(rows[0]), flush=True)


if __name__ == "__main__":
    main()
