#!/usr/bin/env python3
"""Fit and export the three.js scene prototype-memory head (schema v2).

Diagnosis that led to this head (all measured on the held-out validation split):

* A cross-attention slot decoder with explicit canonical slots and separate
  per-field heads (train_head.py) still collapsed to the conditional mean:
  pale vertical stacks that barely depend on the prompt.  Per-part attributes
  are not predictable from the one-pass hidden state beyond per-slot priors
  (per-slot shape probe 12%, per-slot colour probe worse than the median
  baseline), while the prompt hidden state strongly encodes the asset
  category/domain (linear domain probe 93%).
* Therefore the head is a non-parametric prototype memory over the training
  split: it maps the one-pass prompt hidden state to the schema of the nearest
  semantic training prototype, using a standardized mean-pooled hidden vector,
  a frozen random projection for cosine similarity, and a learned linear
  domain classifier to bias retrieval toward the predicted asset domain.

Pipeline (one path, deterministic, no routing/fallback/sampling):
  prompt -> backbone one pass -> mean-pool token hidden rows -> standardize
  x = (h - mean_train) / std_train
  -> domain probs = softmax(W_dom x + b_dom)
  -> projected q = normalize(P x)
  -> score_k = cos(q, proto_emb[k]) + domain_weight * dot(domain_probs, proto_dom[k])
  -> output proto_scene[argmax_k]

Prototypes are only training-split examples; validation is never used for
fitting or selection.  Weights are exported as a GGUF file read by the native
C++ scene head (scene_head.cpp).

Usage:
  python tools/threejs/prototype_head.py \
      --scenes ~/threejs-data/scenes.npz \
      --hidden ~/threejs-data/hidden.npz \
      --out-head ~/threejs-data/threejs-head.gguf \
      --out-report ~/threejs-data/head-report.json \
      --out-pred ~/threejs-data/head-pred-val.npz
"""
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_head as th  # schema constants and target decoding


def schema_metrics(pred_targets, true_targets):
    """Per-field held-out metrics comparing schema-v2 vectors."""
    p2, t2, r2 = th.decode_targets(pred_targets)
    pv, tv, rv = th.decode_targets(true_targets)
    out = {}
    present = pv > 0.5
    pred_p = p2 > 0.5
    out["presence_acc"] = float((pred_p == present).mean())
    out["presence_exact"] = float((pred_p == present).all(axis=1).mean())
    out["predicted_objects_mean"] = float(pred_p.sum(axis=1).mean())
    out["target_objects_mean"] = float(present.sum(axis=1).mean())
    out["shape_acc_present"] = float((t2[present] == tv[present]).mean()) if present.any() else 0.0
    out["shape_acc_all"] = float((t2 == tv).mean())
    rec = {}
    for ci, name in enumerate(th.SHAPE_TYPES):
        m = present & (tv == ci)
        rec[name] = {"count": int(m.sum()),
                     "recall": float((t2[m] == ci).mean()) if m.any() else 0.0}
    out["shape_recall_present"] = rec
    for name, off, n in [("pos", 0, 3), ("size", 3, 3), ("rot", 6, 3),
                         ("color", 9, 3), ("metal", 12, 1), ("rough", 13, 1)]:
        a = r2[:, :th.OBJ_REG].reshape(-1, th.N_OBJECTS, th.OBJ_CONT_DIM)[:, :, off:off + n]
        b = rv[:, :th.OBJ_REG].reshape(-1, th.N_OBJECTS, th.OBJ_CONT_DIM)[:, :, off:off + n]
        e = (a - b)[present]
        out[name + "_mae"] = float(np.abs(e).mean()) if e.size else 0.0
        out[name + "_rmse"] = float(np.sqrt((e ** 2).mean())) if e.size else 0.0
    so = th.OBJ_REG
    out["bg_mae"] = float(np.abs(r2[:, so:so + 3] - rv[:, so:so + 3]).mean())
    azp = np.arctan2(r2[:, so + 3], r2[:, so + 4])
    azt = np.arctan2(rv[:, so + 3], rv[:, so + 4])
    daz = np.abs(np.remainder(azp - azt + math.pi, 2 * math.pi) - math.pi)
    out["cam_az_mae_deg"] = float(daz.mean() * 180.0 / math.pi)
    out["cam_el_mae"] = float(np.abs(r2[:, so + 5] - rv[:, so + 5]).mean())
    out["cam_dist_rel_mae"] = float((np.abs(r2[:, so + 6] - rv[:, so + 6]) /
                                     (np.abs(rv[:, so + 6]) + 1e-6)).mean())
    out["cam_fov_mae"] = float(np.abs(r2[:, so + 7] - rv[:, so + 7]).mean())
    out["cam_target_mae"] = float(np.abs(r2[:, so + 8:so + 11] - rv[:, so + 8:so + 11]).mean())
    out["dir_mae"] = float(np.abs(r2[:, so + 11:so + 14] - rv[:, so + 11:so + 14]).mean())
    out["lcol_mae"] = float(np.abs(r2[:, so + 14:so + 17] - rv[:, so + 14:so + 17]).mean())
    out["lint_mae"] = float(np.abs(r2[:, so + 17] - rv[:, so + 17]).mean())
    out["acol_mae"] = float(np.abs(r2[:, so + 18:so + 21] - rv[:, so + 18:so + 21]).mean())
    out["aint_mae"] = float(np.abs(r2[:, so + 21] - rv[:, so + 21]).mean())
    diff = r2 - rv
    out["reg_mse_normalized"] = float((diff ** 2).mean())
    out["reg_l1_normalized"] = float(np.abs(diff).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--out-head", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--out-pred")
    ap.add_argument("--proj-dim", type=int, default=256)
    ap.add_argument("--proj-mode", choices=["random", "ridge"], default="random")
    ap.add_argument("--ridge-k", type=int, default=64)
    ap.add_argument("--ridge-alpha", type=float, default=1000.0)
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--rand-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--epochs-domain", type=int, default=20)
    ap.add_argument("--domain-weight", type=float, default=1.0)
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))

    sc = np.load(args.scenes, allow_pickle=True)
    hi = np.load(args.hidden, allow_pickle=True)
    ids = [str(x) for x in sc["ids"]]
    hid_ids = [str(x) for x in hi["ids"]]
    if hid_ids != ids:
        idx = {h: i for i, h in enumerate(hid_ids)}
        order = np.array([idx[i] for i in ids])
    else:
        order = np.arange(len(ids))
    ids_h = [hid_ids[i] for i in order]
    X = hi["mean_pool"][order].astype(np.float32)
    splits = np.asarray([str(s) for s in sc["splits"]])
    targets = np.asarray(sc["targets"], dtype=np.float32)
    if targets.shape[1] != th.TARGET_DIM:
        raise SystemExit("scenes target dim %d != expected %d" % (targets.shape[1], th.TARGET_DIM))
    domains = np.asarray([str(x) for x in sc["domains"]])
    uniq_domains = sorted(set(domains.tolist()))
    y = np.array([uniq_domains.index(d) for d in domains], dtype=np.int64)
    tr = np.where(splits == "train")[0]
    va = np.where(splits == "validation")[0]
    if len(tr) == 0 or len(va) == 0:
        raise SystemExit("need train and validation rows")

    # train-only standardization of the mean-pooled hidden state
    in_mean = X[tr].mean(axis=0).astype(np.float32)
    in_std = np.maximum(X[tr].std(axis=0), 1e-4).astype(np.float32)
    Xs = (X - in_mean) / in_std

    # linear domain classifier on train split
    torch.manual_seed(0)
    clf = nn.Linear(X.shape[1], len(uniq_domains))
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=0.01)
    Xtr = torch.from_numpy(Xs[tr])
    ytr = torch.from_numpy(y[tr])
    t0 = time.time()
    for ep in range(args.epochs_domain):
        perm = torch.randperm(len(tr))
        for s in range(0, len(tr), 128):
            b = perm[s:s + 128]
            loss = F.cross_entropy(clf(Xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    clf.eval()
    with torch.no_grad():
        logits_all = clf(torch.from_numpy(Xs))
        probs = torch.softmax(logits_all, dim=1).numpy().astype(np.float32)
        dom_acc = float((probs[va].argmax(1) == y[va]).mean())
    print("domain classifier val acc %.3f (%.0fs)" % (dom_acc, time.time() - t0), flush=True)

    proj_bias = None
    if args.proj_mode == "ridge":
        Ytr = targets[tr].astype(np.float64)
        ymu = Ytr.mean(axis=0)
        Yc = Ytr - ymu
        cov = (Yc.T @ Yc) / max(len(tr) - 1, 1)
        vals, vecs = np.linalg.eigh(cov)
        order_y = np.argsort(vals)[::-1][:args.ridge_k]
        Wt = vecs[:, order_y]
        t_std = np.sqrt(np.maximum(vals[order_y], 1e-6))
        Z = ((targets.astype(np.float64) - ymu) @ Wt) / t_std
        A = np.concatenate([Xs[tr].astype(np.float64), np.ones((len(tr), 1))], axis=1)
        reg = np.eye(A.shape[1]) * args.ridge_alpha
        reg[-1, -1] = 0.0
        Wr = np.linalg.solve(A.T @ A + reg, A.T @ Z[tr]).astype(np.float32)
        P = Wr[:-1].T.copy()
        proj_bias = Wr[-1].copy()
        proj_dim_used = args.ridge_k
        Xp = Xs @ P.T + proj_bias
    else:
        rs = np.random.RandomState(args.seed)
        P = (rs.randn(args.proj_dim, X.shape[1]).astype(np.float32) / math.sqrt(X.shape[1]))
        proj_dim_used = args.proj_dim
        Xp = Xs @ P.T
    Xpn = Xp / (np.linalg.norm(Xp, axis=1, keepdims=True) + 1e-9)

    # Exclude training prototypes whose schema has no object/background colour
    # contrast: those scenes render blank (white-on-white) and cannot be judged
    # as a scene.  This is a training-split data-quality filter, not a prompt rule.
    def scene_contrast(t):
        bg = t[th.N_OBJECTS * th.OBJ_DIM:th.N_OBJECTS * th.OBJ_DIM + 3]
        vals = []
        for j in range(th.N_OBJECTS):
            o = t[j * th.OBJ_DIM:(j + 1) * th.OBJ_DIM]
            if o[0] > 0.5:
                vals.append(float(np.abs(o[1 + th.N_SHAPE + 9:1 + th.N_SHAPE + 12] - bg).max()))
        return max(vals) if vals else 0.0
    contrast = np.array([scene_contrast(targets[i]) for i in tr], dtype=np.float32)
    proto_ids = tr[contrast >= 0.12]
    proto_emb = Xpn[proto_ids].astype(np.float32)
    proto_dom = probs[proto_ids].astype(np.float32)
    proto_scene = targets[proto_ids].astype(np.float32)
    proto_domains = domains[proto_ids]

    rand_proto_emb = None
    rand_weight = args.rand_weight if args.proj_mode == "ridge" else 0.0
    if rand_weight > 0.0:
        rs_r = np.random.RandomState(args.seed)
        Prand = (rs_r.randn(256, X.shape[1]).astype(np.float32) / math.sqrt(X.shape[1]))
        Xr = Xs @ Prand.T
        Xrn = Xr / (np.linalg.norm(Xr, axis=1, keepdims=True) + 1e-9)
        rand_proto_emb = Xrn[proto_ids].astype(np.float32)

    # retrieve for validation
    topk = max(1, min(args.topk, len(proto_ids)))
    idx_sel = []
    pred_targets_list = []
    for s in range(0, len(va), 128):
        b = va[s:s + 128]
        sim = Xpn[b] @ proto_emb.T
        dom_sim = probs[b] @ proto_dom.T
        score = sim + args.domain_weight * dom_sim
        if rand_proto_emb is not None:
            score = score + rand_weight * (Xrn[b] @ rand_proto_emb.T)
        order_k = np.argsort(-score, axis=1)[:, :topk]
        idx_sel.append(proto_ids[order_k[:, 0]])
        best_t = targets[proto_ids[order_k]].astype(np.float32)
        pred_targets_list.append(best_t.mean(axis=1))
    idx_sel = np.concatenate(idx_sel)
    pred_targets = np.concatenate(pred_targets_list, axis=0).astype(np.float32)
    m = schema_metrics(pred_targets, targets[va])
    dom_match = float((domains[idx_sel] == domains[va]).mean())
    print(json.dumps(m, indent=2))
    print("domain match acc %.3f" % dom_match)

    report = {
        "head_type": "prototype_memory_v2",
        "schema_version": 2,
        "train": int(len(tr)),
        "val": int(len(va)),
        "input_dim": 2560,
        "proj_dim": proj_dim_used,
        "proj_mode": args.proj_mode,
        "ridge_k": args.ridge_k if args.proj_mode == "ridge" else 0,
        "ridge_alpha": args.ridge_alpha if args.proj_mode == "ridge" else 0.0,
        "topk": topk,
        "rand_weight": rand_weight,
        "n_proto": int(len(proto_ids)),
        "n_domains": int(len(uniq_domains)),
        "domain_weight": args.domain_weight,
        "domain_clf_val_acc": dom_acc,
        "domain_match_acc": dom_match,
        "epochs_domain": args.epochs_domain,
        "seed": args.seed,
        "n_objects": th.N_OBJECTS,
        "n_shape": th.N_SHAPE,
        "obj_dim": th.OBJ_DIM,
        "scene_dim": th.SCENE_DIM,
        "target_dim": th.TARGET_DIM,
        "val_metrics": m,
        "notes": "Prototype memory: nearest training-split scene prototype in standardized "
                 "mean-pooled hidden space (frozen random projection cosine + learned domain "
                 "classifier similarity). Validation split is never used for fitting/selection. "
                 "Training prototypes with object/background colour contrast below 0.12 are "
                 "excluded because their schema renders blank.",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_report)), exist_ok=True)
    with open(args.out_report, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", args.out_report)

    if args.out_pred:
        np.savez(args.out_pred, ids=np.asarray([ids[i] for i in va]),
                 targets=pred_targets)
        print("wrote", args.out_pred)

    # ---- GGUF export ----
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))
    from gguf import GGUFWriter
    w = GGUFWriter(args.out_head, arch="threejs_scene_head")
    w.add_uint32("threejs.schema_version", 2)
    w.add_uint32("threejs.head_mode", 2)  # 2 = prototype memory head
    w.add_uint32("threejs.input_dim", 2560)
    w.add_uint32("threejs.proj_dim", proj_dim_used)
    w.add_uint32("threejs.topk", topk)
    w.add_float32("threejs.rand_weight", float(rand_weight))
    w.add_uint32("threejs.rand_dim", 256 if rand_proto_emb is not None else 0)
    w.add_uint32("threejs.n_proto", int(len(proto_ids)))
    w.add_uint32("threejs.n_domains", int(len(uniq_domains)))
    w.add_uint32("threejs.n_objects", th.N_OBJECTS)
    w.add_uint32("threejs.n_shape", th.N_SHAPE)
    w.add_uint32("threejs.obj_dim", th.OBJ_DIM)
    w.add_uint32("threejs.scene_dim", th.SCENE_DIM)
    w.add_uint32("threejs.target_dim", th.TARGET_DIM)
    w.add_string("threejs.description", "System-one three.js scene prototype-memory head v2 on Qwen3.5-4B-3D-Coder hidden states")
    def put(name, arr):
        w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)))
    put("in_mean", in_mean)
    put("in_std", in_std)
    put("proj.weight", P)
    if proj_bias is not None:
        put("proj.bias", proj_bias)
    if rand_proto_emb is not None:
        put("rand.weight", Prand)
        put("rand_proto_emb", rand_proto_emb)
    put("dom.weight", clf.weight.detach().cpu().numpy())
    put("dom.bias", clf.bias.detach().cpu().numpy())
    put("proto_emb", proto_emb)
    put("proto_dom", proto_dom)
    put("proto_scene", proto_scene)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", args.out_head, "%.2f MiB" % (os.path.getsize(args.out_head) / 1048576.0))


if __name__ == "__main__":
    main()
