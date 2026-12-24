#!/usr/bin/env python3
"""Tune three.js prototype retrieval: ridge k/alpha, random-projection blend,
and top-k prototype averaging.  Reports held-out schema metrics."""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_head as th
import prototype_head as ph


def fit_domain(Xs, tr, y, n_class):
    torch.manual_seed(0)
    clf = nn.Linear(Xs.shape[1], n_class)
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
        return torch.softmax(clf(torch.from_numpy(Xs)), dim=1).numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--hidden", required=True)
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
    probs = fit_domain(Xs, tr, y, len(uniq))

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
    Ttr = targets[pid].astype(np.float32)

    # random projection baseline
    rs = np.random.RandomState(7)
    Pr = (rs.randn(256, X.shape[1]).astype(np.float32) / math.sqrt(X.shape[1]))
    Qr = Xs @ Pr.T
    Qr = Qr / (np.linalg.norm(Qr, axis=1, keepdims=True) + 1e-9)
    pe_r = Qr[pid]
    pd = probs[pid]

    # target PCA + ridge fits
    Ytr = targets[tr].astype(np.float64)
    ymu = Ytr.mean(0)
    Yc = Ytr - ymu
    cov = (Yc.T @ Yc) / max(len(tr) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    oy = np.argsort(vals)[::-1]
    Wt = vecs[:, oy[:128]]
    t_std = np.sqrt(np.maximum(vals[oy[:128]], 1e-6))
    Z = ((targets.astype(np.float64) - ymu) @ Wt) / t_std
    A = np.concatenate([Xs[tr].astype(np.float64), np.ones((len(tr), 1))], axis=1)
    AtA = A.T @ A
    AtZ = A.T @ Z[tr]
    Av = np.concatenate([Xs, np.ones((len(Xs), 1))], axis=1)

    rows = []
    for alpha in (300.0, 1000.0, 3000.0):
        reg = np.eye(A.shape[1]) * alpha
        reg[-1, -1] = 0.0
        Wr = np.linalg.solve(AtA + reg, AtZ).astype(np.float32)
        for k in (32, 48, 64, 96, 128):
            Q = (Av @ Wr[:, :k]).astype(np.float32)
            Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
            pe = Q[pid]
            sim = Q[va] @ pe.T
            ds = probs[va] @ pd.T
            for wr in (0.0, 0.25):
                score = sim + ds + wr * (Qr[va] @ pe_r.T)
                order_v = np.argsort(-score, axis=1)
                for topk in (1, 3, 5):
                    sel = order_v[:, :topk]
                    if topk == 1:
                        pred = Ttr[sel[:, 0]]
                    else:
                        pred = Ttr[sel].mean(axis=1)
                    m = ph.schema_metrics(pred, targets[va])
                    dm = float((domains[pid[sel[:, 0]]] == domains[va]).mean())
                    row = {"alpha": alpha, "k": k, "w_rand": wr, "topk": topk,
                           "domain_match": dm, "reg_l1": m["reg_l1_normalized"],
                           "shape_acc": m["shape_acc_present"], "color_mae": m["color_mae"],
                           "bg_mae": m["bg_mae"], "pos_mae": m["pos_mae"],
                           "presence_exact": m["presence_exact"]}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    rows.sort(key=lambda r: (r["reg_l1"], -r["shape_acc"]))
    print("BEST:", json.dumps(rows[0]))
    with open(args.out_report, "w") as f:
        json.dump({"best": rows[0], "rows": rows}, f, indent=2)
    print("wrote", args.out_report)


if __name__ == "__main__":
    main()
