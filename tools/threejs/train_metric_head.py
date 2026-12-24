#!/usr/bin/env python3
"""Metric-learning experiments for the prototype scene head (text + image).

Tests retrieval in spaces other than the frozen random projection:
  * PCA whitening of the standardized hidden state (unsupervised)
  * ridge regression onto a PCA-compressed target space (predict scene
    coefficients, then retrieve nearest prototype in that predicted space)
  * top-k prototype blending in schema space
Reports held-out schema metrics, domain match and preview-image similarity.
"""
import argparse
import json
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
        probs = torch.softmax(clf(torch.from_numpy(Xs)), dim=1).numpy()
    return probs


def pca_fit(X, k):
    mu = X.mean(0)
    Xc = X - mu
    # covariance in D x D is 2560^2 ~ manageable (26 MB), but use SVD on centered data
    # (n x D) with randomized-ish full SVD is heavy; use eig of D x D covariance
    cov = (Xc.T @ Xc) / max(len(X) - 1, 1)
    vals, vecs = np.linalg.eigh(cov.astype(np.float64))
    idx = np.argsort(vals)[::-1][:k]
    W = vecs[:, idx].astype(np.float32)
    v = vals[idx].astype(np.float32)
    return mu.astype(np.float32), W, v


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
    dom_acc = float((probs[va].argmax(1) == y[va]).mean())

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

    results = []

    def evaluate(name, Q, extra=""):
        Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
        pe = Q[pid]
        pd = probs[pid]
        sim = Q[va] @ pe.T
        ds = probs[va] @ pd.T
        sel = pid[(sim + ds).argmax(1)]
        m = ph.schema_metrics(targets[sel], targets[va])
        dm = float((domains[sel] == domains[va]).mean())
        row = {"name": name, "extra": extra, "domain_match": dm,
               "reg_l1": m["reg_l1_normalized"], "shape_acc": m["shape_acc_present"],
               "color_mae": m["color_mae"], "bg_mae": m["bg_mae"],
               "pos_mae": m["pos_mae"]}
        results.append(row)
        print(json.dumps(row), flush=True)
        return sim, ds

    rs = np.random.RandomState(7)
    P = rs.randn(256, X.shape[1]).astype(np.float32) / np.sqrt(X.shape[1])
    evaluate("random_proj_std", Xs @ P.T)
    evaluate("raw_hidden_center", (X - mu))
    evaluate("raw_hidden_std", Xs)
    pmu, W, v = pca_fit(X[tr], 256)
    for k in (32, 64, 128, 256):
        Wk = W[:, :k]
        vk = v[:k]
        Z = (X - pmu) @ Wk
        evaluate("pca_%d" % k, Z)
        Zw = Z / (np.sqrt(vk) + 1e-4)
        evaluate("pca_white_%d" % k, Zw)

    # ridge to PCA target space
    Y = targets[tr].astype(np.float64)
    ymu = Y.mean(0)
    Yc = Y - ymu
    cov = (Yc.T @ Yc) / max(len(tr) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    order_y = np.argsort(vals)[::-1]
    for k in (16, 32, 64):
        Wt = vecs[:, order_y[:k]].astype(np.float32)
        t_std = np.sqrt(np.maximum(vals[order_y[:k]], 1e-6)).astype(np.float32)
        Zt = (targets - ymu) @ Wt  # n x k
        Xtr = torch.from_numpy(Xs[tr])
        Ztr = torch.from_numpy((Zt[tr] / t_std).astype(np.float32))
        for alpha in (100.0, 1000.0, 10000.0, 100000.0):
            D = Xs.shape[1] + 1
            A = np.concatenate([Xs[tr].astype(np.float64), np.ones((len(tr), 1))], axis=1)
            reg = np.eye(D) * alpha
            reg[-1, -1] = 0.0
            Wr = np.linalg.solve(A.T @ A + reg, A.T @ Zt[tr].astype(np.float64)).astype(np.float32)
            Pv = np.concatenate([Xs, np.ones((len(Xs), 1))], axis=1) @ Wr
            evaluate("ridge_target_k%d_a%g" % (k, alpha), Pv)
    with open(args.out_report, "w") as f:
        json.dump({"domain_clf_val_acc": dom_acc, "results": results}, f, indent=2)
    print("wrote", args.out_report)


if __name__ == "__main__":
    main()
