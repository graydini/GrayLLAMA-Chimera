#!/usr/bin/env python3
"""Evaluate a lexical name prior on top of the SVG text head."""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from collections import Counter


def load_preview_feats(previews_dir, splits, ids):
    n = len(ids)
    feats = np.zeros((n, 18 * 24 * 3), dtype=np.float32)
    for i, (split, iid) in enumerate(zip(splits, ids)):
        p = os.path.join(previews_dir, split, iid + ".png")
        if os.path.exists(p):
            im = Image.open(p).convert("RGB").resize((24, 18), Image.BILINEAR)
            feats[i] = np.asarray(im, dtype=np.float32).reshape(-1) / 255.0
    return feats


def toks(name):
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--previews-dir", required=True)
    ap.add_argument("--out", required=True)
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
    # idf token vectors
    dtoks = [set(toks(n)) for n in names]
    df = Counter()
    for ds in dtoks:
        df.update(ds)
    N = len(dtoks)
    idf = {t: math.log((N + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def vec(ds):
        v = np.zeros(len(vocab), dtype=np.float32)
        for t in ds:
            v[vidx[t]] = idf[t]
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
    vocab = sorted(idf)
    vidx = {t: i for i, t in enumerate(vocab)}
    Vn = np.stack([vec(ds) for ds in dtoks])

    proto = tr
    lex_sim = (Vn[va] @ Vn[proto].T).astype(np.float32)
    # jaccard token overlap
    jac = np.zeros_like(lex_sim)
    for a in range(len(va)):
        sa = dtoks[va[a]]
        for b in range(len(proto)):
            sb = dtoks[proto[b]]
            jac[a, b] = len(sa & sb) / max(len(sa | sb), 1)

    # ridge a=100 k=48
    Ytr = feats[tr].astype(np.float64); ymu = Ytr.mean(0); Yc = Ytr - ymu
    cov = (Yc.T @ Yc) / max(len(tr) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    oy = np.argsort(vals)[::-1][:48]
    Wt = vecs[:, oy]; t_std = np.sqrt(np.maximum(vals[oy], 1e-6))
    Z = ((feats.astype(np.float64) - ymu) @ Wt) / t_std
    A = np.concatenate([Xs[tr].astype(np.float64), np.ones((len(tr), 1))], axis=1)
    reg = np.eye(A.shape[1]) * 100.0; reg[-1, -1] = 0.0
    Wr = np.linalg.solve(A.T @ A + reg, A.T @ Z[tr]).astype(np.float32)
    Xp = np.concatenate([Xs, np.ones((len(Xs), 1))], axis=1) @ Wr
    Xpn = Xp / (np.linalg.norm(Xp, axis=1, keepdims=True) + 1e-9)
    rid = (Xpn[va] @ Xpn[proto].T).astype(np.float32)
    dom = (probs[va] @ probs[proto].T).astype(np.float32)

    wset = [set(toks(n)) for n in names]

    def eval_sel(sel, label):
        idx = sel
        v_img, r_img = feats[va], feats[idx]
        mae = float(np.abs(v_img - r_img).mean())
        ca = v_img - v_img.mean(1, keepdims=True)
        cb = r_img - r_img.mean(1, keepdims=True)
        cos = float(((ca * cb).sum(1) / (np.linalg.norm(ca, axis=1) *
                                         np.linalg.norm(cb, axis=1) + 1e-8)).mean())
        tok = float(np.mean([len(wset[va[i]] & wset[sel[i]]) / max(len(wset[va[i]]), 1)
                             for i in range(len(va))]))
        domm = float(np.mean([sources[va[i]] == sources[sel[i]] for i in range(len(va))]))
        r = {"label": label, "cos": cos, "mae": mae, "tok": tok, "dom": domm}
        print(json.dumps(r), flush=True)
        return r

    rows = []
    for lname, lm in (("idf", lex_sim), ("jac", jac)):
        rows.append(eval_sel(proto[lm.argmax(1)], f"lexonly-{lname}"))
    for dw in (1.0, 2.0):
        for lname, lm in (("idf", lex_sim), ("jac", jac)):
            for lam in (0.0, 0.1, 0.2, 0.4, 0.8, 1.5):
                score = rid + dw * dom + lam * lm
                sel = proto[score.argmax(1)]
                r = eval_sel(sel, f"dw={dw} {lname} lam={lam}")
                r.update({"dw": dw, "lex": lname, "lam": lam})
                rows.append(r)
    with open(args.out, "w") as f:
        json.dump({"rows": rows}, f, indent=2)
    rows.sort(key=lambda r: -r["cos"])
    print("BEST", json.dumps(rows[0]), flush=True)


if __name__ == "__main__":
    main()
