#!/usr/bin/env python3
"""Experiments for both three.js heads (text + image): add colour-layout
features from the preview image to the prototype score, and test simple
learned projections for retrieval.  Reports held-out schema metrics, domain
match, and preview-image similarity of the retrieved training prototype."""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_head as th
import prototype_head as ph


def load_img_feats(previews_dir, splits, ids):
    feats = []
    hists = []
    for split, iid in zip(splits, ids):
        p = os.path.join(previews_dir, split, iid + ".png")
        im = Image.open(p).convert("RGB").resize((24, 18), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 255.0
        feats.append(a.reshape(-1))
        h, _ = np.histogramdd(
            a.reshape(-1, 3), bins=(6, 6, 6), range=((0, 1), (0, 1), (0, 1)))
        h = h.reshape(-1)
        hists.append(h / (h.sum() + 1e-6))
    return np.stack(feats), np.stack(hists)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--previews-dir", required=True)
    ap.add_argument("--out-report", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    sc = np.load(args.scenes, allow_pickle=True)
    hi = np.load(args.hidden, allow_pickle=True)
    ids = [str(x) for x in sc["ids"]]
    hid_ids = [str(x) for x in hi["ids"]]
    idx = {h: i for i, h in enumerate(hid_ids)}
    order = np.array([idx[i] for i in ids])
    X = hi["mean_pool"][order].astype(np.float32)
    splits = np.asarray([str(s) for s in sc["splits"]])
    targets = np.asarray(sc["targets"], np.float32)
    domains = np.asarray([str(x) for x in sc["domains"]])
    uniq = sorted(set(domains.tolist()))
    y = np.array([uniq.index(d) for d in domains], dtype=np.int64)
    tr = np.where(splits == "train")[0]
    va = np.where(splits == "validation")[0]

    mu = X[tr].mean(0)
    sd = np.maximum(X[tr].std(0), 1e-4)
    Xs = (X - mu) / sd
    torch.manual_seed(0)
    clf = nn.Linear(X.shape[1], len(uniq))
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=0.01)
    Xtr = torch.from_numpy(Xs[tr])
    ytr = torch.from_numpy(y[tr])
    for ep in range(20):
        perm = torch.randperm(len(tr))
        for s in range(0, len(tr), 128):
            b = perm[s:s + 128]
            loss = F.cross_entropy(clf(Xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        probs = torch.softmax(clf(torch.from_numpy(Xs)), dim=1).numpy()
    dom_acc = float((probs[va].argmax(1) == y[va]).mean())

    # contrast filter
    def contrast(t):
        bg = t[th.N_OBJECTS * th.OBJ_DIM:th.N_OBJECTS * th.OBJ_DIM + 3]
        vals = []
        for j in range(th.N_OBJECTS):
            o = t[j * th.OBJ_DIM:(j + 1) * th.OBJ_DIM]
            if o[0] > 0.5:
                vals.append(float(np.abs(o[1 + th.N_SHAPE + 9:1 + th.N_SHAPE + 12] - bg).max()))
        return max(vals) if vals else 0.0
    c = np.array([contrast(targets[i]) for i in tr])
    pid = tr[c >= 0.12]

    rs = np.random.RandomState(7)
    P = (rs.randn(256, X.shape[1]).astype(np.float32) / np.sqrt(X.shape[1]))
    Q = Xs @ P.T
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
    pe_h = Q[pid]
    pd_h = probs[pid]

    feats, hists = load_img_feats(args.previews_dir, splits, ids)
    # normalize image pixel vectors
    fn = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    pe_img = fn[pid]
    pd_dom = domains[pid]

    print("domain val acc %.3f" % dom_acc, flush=True)
    rows = []
    for w_img in (0.0, 0.25, 0.5, 1.0):
        for w_hist in (0.0, 0.5):
            sim = Q[va] @ pe_h.T
            ds = probs[va] @ pd_h.T
            isim = fn[va] @ pe_img.T
            score = sim + ds + w_img * isim + w_hist * (hists[va] @ hists[pid].T)
            sel = pid[score.argmax(1)]
            m = ph.schema_metrics(targets[sel], targets[va])
            dm = float((domains[sel] == domains[va]).mean())
            # retrieval visual similarity: reference preview of val vs retrieved prototype preview
            v_img = feats[va]
            r_img = feats[sel]
            mae = float(np.abs(v_img - r_img).mean())
            cva = v_img - v_img.mean(1, keepdims=True)
            cr = r_img - r_img.mean(1, keepdims=True)
            cos = float(((cva * cr).sum(1) / (np.linalg.norm(cva, axis=1) *
                                              np.linalg.norm(cr, axis=1) + 1e-8)).mean())
            row = {"w_img": w_img, "w_hist": w_hist, "domain_match": dm,
                   "reg_l1": m["reg_l1_normalized"], "shape_acc": m["shape_acc_present"],
                   "color_mae": m["color_mae"], "bg_mae": m["bg_mae"],
                   "img_mae": mae, "img_cos": cos}
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(args.out_report, "w") as f:
        json.dump({"domain_clf_val_acc": dom_acc, "rows": rows}, f, indent=2)
    print("wrote", args.out_report)


if __name__ == "__main__":
    main()
