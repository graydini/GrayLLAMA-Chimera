#!/usr/bin/env python3
"""Probe linear/ridge prediction from screenshot hidden states on held-out val."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_head as th
import prototype_head as ph


def fit_ridge(Xtr, Ytr, alphas):
    # Xtr: [N,D], Ytr: [N,T], already standardized X.
    X = torch.from_numpy(Xtr)
    Y = torch.from_numpy(Ytr)
    G = X.T @ X
    B = X.T @ Y
    eye = torch.eye(X.shape[1])
    out = {}
    for a in alphas:
        t0 = time.time()
        W = torch.linalg.solve(G + a * eye, B)
        pred = (X @ W).numpy()
        out[a] = (W, pred)
        print("alpha", a, "fit %.1fs" % (time.time() - t0), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--out-pred")
    ap.add_argument("--alphas", default="1,10,100,1000")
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
    Y = np.asarray(sc["targets"], dtype=np.float32)
    tr = np.where(splits == "train")[0]
    va = np.where(splits == "validation")[0]
    mu = X[tr].mean(axis=0)
    sd = np.maximum(X[tr].std(axis=0), 1e-4)
    Xs = (X - mu) / sd
    alphas = [float(x) for x in args.alphas.split(",")]
    fits = fit_ridge(Xs[tr], Y[tr], alphas)
    best = None
    for a in alphas:
        W, _ = fits[a]
        pred = (torch.from_numpy(Xs[va]) @ W).numpy().astype(np.float32)
        m = ph.schema_metrics(pred, Y[va])
        keys = ["presence_acc", "presence_exact", "shape_acc_present", "pos_mae",
                "size_mae", "rot_mae", "color_mae", "metal_mae", "rough_mae",
                "bg_mae", "cam_az_mae_deg", "cam_fov_mae", "reg_l1_normalized"]
        print("alpha", a, json.dumps({k: round(m[k], 4) for k in keys}), flush=True)
        report_key = "alpha_%g" % a
        if best is None or m["reg_l1_normalized"] < best[1]["reg_l1_normalized"]:
            best = (a, m, pred, W)
    a, m, pred, W = best
    report = {
        "head_type": "image_ridge_v2",
        "schema_version": 2,
        "selected_alpha": a,
        "train": int(len(tr)),
        "val": int(len(va)),
        "val_metrics": m,
    }
    with open(args.out_report, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", args.out_report, "best alpha", a)
    if args.out_pred:
        np.savez(args.out_pred, ids=np.asarray([ids[i] for i in va]),
                 targets=pred)
        print("wrote", args.out_pred)


if __name__ == "__main__":
    main()
