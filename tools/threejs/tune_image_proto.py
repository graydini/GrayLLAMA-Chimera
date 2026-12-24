#!/usr/bin/env python3
"""Sweep simple retrieval variants for the screenshot prototype head."""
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


def evaluate(X, tr, va, domains, targets, y):
    uniq = sorted(set(domains.tolist()))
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

    # contrast filter on training prototypes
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
    out = []
    for space in ("std", "center"):
        if space == "std":
            Z = Xs
        else:
            Z = X - mu
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
        for seed, pdim in [(7, 256), (0, 256), (42, 256), (7, 512), (7, 128)]:
            rs = np.random.RandomState(seed)
            P = rs.randn(pdim, Z.shape[1]).astype(np.float32) / np.sqrt(Z.shape[1])
            Q = Z @ P.T
            Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
            pe = Q[pid]
            pd = probs[pid]
            for dw in (0.0, 0.5, 1.0):
                sim = Q[va] @ pe.T
                ds = probs[va] @ pd.T
                sel = pid[(sim + dw * ds).argmax(1)]
                m = ph.schema_metrics(targets[sel], targets[va])
                dm = float((domains[sel] == domains[va]).mean())
                out.append({"space": space, "seed": seed, "proj_dim": pdim, "domain_weight": dw,
                            "domain_match": dm, "shape_acc": m["shape_acc_present"],
                            "presence_exact": m["presence_exact"], "pos_mae": m["pos_mae"],
                            "color_mae": m["color_mae"], "bg_mae": m["bg_mae"],
                            "reg_l1": m["reg_l1_normalized"]})
    return dom_acc, out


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
    dom_acc, rows = evaluate(X, tr, va, domains, targets, y)
    rows.sort(key=lambda r: (r["reg_l1"], -r["shape_acc"]))
    print("domain val acc", round(dom_acc, 3))
    for r in rows[:12]:
        print(json.dumps(r))
    print("baseline std/7/256/1.0:")
    for r in rows:
        if r["space"] == "std" and r["seed"] == 7 and r["proj_dim"] == 256 and r["domain_weight"] == 1.0:
            print(json.dumps(r))
    with open(args.out_report, "w") as f:
        json.dump({"domain_clf_val_acc": dom_acc, "rows": rows}, f, indent=2)
    print("wrote", args.out_report)


if __name__ == "__main__":
    main()
