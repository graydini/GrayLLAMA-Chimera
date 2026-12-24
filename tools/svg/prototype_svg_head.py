#!/usr/bin/env python3
"""Fit and export the SVG prototype-memory head (text or image input).

One pass over the prompt / screenshot gives a 2560-d hidden vector.  The head
standardizes it, predicts a domain distribution, projects it with a frozen
random projection, and returns the SVG code of the nearest training-split SVG
prototype (cosine similarity + domain similarity).  The prototype SVG code is
stored inside the GGUF as an I8 byte tensor with F32 offsets.

Usage:
  python tools/svg/prototype_svg_head.py \
      --items ~/svg-data/svg-items.npz \
      --hidden ~/svg-data/hidden-text.npz \
      --previews-dir ~/svg-data/previews-by-id \
      --out-head ~/svg-data/svg-head-text.gguf \
      --out-report ~/svg-data/head-report-svg-text.json
"""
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "threejs"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))


def name_tokens(name):
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def load_preview_feats(previews_dir, splits, ids):
    n = len(ids)
    feats = np.zeros((n, 24 * 18 * 3), dtype=np.float32)
    for i, (split, iid) in enumerate(zip(splits, ids)):
        p = os.path.join(previews_dir, split, iid + ".png")
        if os.path.exists(p):
            im = Image.open(p).convert("RGB").resize((24, 18), Image.BILINEAR)
            feats[i] = np.asarray(im, dtype=np.float32).reshape(-1) / 255.0
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--previews-dir", required=True)
    ap.add_argument("--out-head", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--out-pred")
    ap.add_argument("--proj-dim", type=int, default=256)
    ap.add_argument("--proj-mode", choices=["random", "ridge"], default="random")
    ap.add_argument("--ridge-k", type=int, default=64)
    ap.add_argument("--ridge-alpha", type=float, default=1000.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--epochs-domain", type=int, default=20)
    ap.add_argument("--domain-weight", type=float, default=1.0)
    ap.add_argument("--raw-weight", type=float, default=0.0)
    ap.add_argument("--lex-weight", type=float, default=0.0)
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))

    it = np.load(args.items, allow_pickle=True)
    hi = np.load(args.hidden, allow_pickle=True)
    ids = [str(x) for x in it["ids"]]
    hid_ids = [str(x) for x in hi["ids"]]
    idx = {h: i for i, h in enumerate(hid_ids)}
    order = np.array([idx[i] for i in ids])
    X = hi["mean_pool"][order].astype(np.float32)
    splits = np.asarray([str(s) for s in it["splits"]])
    prompts = [str(x) for x in it["prompts"]]
    names = [str(x) for x in it["names"]]
    sources = [str(x) for x in it["sources"]]
    svgs = [str(x) for x in it["svg"]]
    tr = np.where(splits == "train")[0]
    va = np.where(splits == "validation")[0]
    if len(tr) == 0 or len(va) == 0:
        raise SystemExit("need train and validation rows")

    uniq_domains = sorted(set(sources))
    if len(uniq_domains) < 2:
        uniq_domains = ["all"]
    y = np.array([uniq_domains.index(s) for s in sources], dtype=np.int64)

    in_mean = X[tr].mean(axis=0).astype(np.float32)
    in_std = np.maximum(X[tr].std(axis=0), 1e-4).astype(np.float32)
    Xs = (X - in_mean) / in_std

    torch.manual_seed(0)
    clf = nn.Linear(X.shape[1], len(uniq_domains))
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=0.01)
    Xtr = torch.from_numpy(Xs[tr])
    ytr = torch.from_numpy(y[tr])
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
        probs = torch.softmax(clf(torch.from_numpy(Xs)), dim=1).numpy().astype(np.float32)
        dom_acc = float((probs[va].argmax(1) == y[va]).mean())

    proj_bias = None
    if args.proj_mode == "ridge":
        feats_all = load_preview_feats(args.previews_dir, splits, ids)
        Ytr = feats_all[tr].astype(np.float64)
        ymu = Ytr.mean(axis=0)
        Yc = Ytr - ymu
        cov = (Yc.T @ Yc) / max(len(tr) - 1, 1)
        vals, vecs = np.linalg.eigh(cov)
        order_y = np.argsort(vals)[::-1][:args.ridge_k]
        Wt = vecs[:, order_y]
        t_std = np.sqrt(np.maximum(vals[order_y], 1e-6))
        Z = ((feats_all.astype(np.float64) - ymu) @ Wt) / t_std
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

    proto_ids = tr
    proto_emb = Xpn[proto_ids].astype(np.float32)
    proto_dom = probs[proto_ids].astype(np.float32)
    proto_ids_list = [str(ids[i]) for i in proto_ids]
    raw_weight = args.raw_weight if args.proj_mode == "ridge" else 0.0
    lex_weight = args.lex_weight
    proto_raw = None
    if raw_weight > 0.0:
        Xh = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
        proto_raw = Xh[proto_ids].astype(np.float32)
    jac = None
    if lex_weight > 0.0:
        tr_sets = [set(name_tokens(names[i])) for i in tr]
        va_sets = [set(name_tokens(names[i])) for i in va]
        vocab = sorted(set().union(*tr_sets)) if tr_sets else []
        vidx = {t: j for j, t in enumerate(vocab)}
        M = np.zeros((len(va), max(len(vocab), 1)), dtype=np.float32)
        for r, s in enumerate(va_sets):
            for t in s:
                if t in vidx:
                    M[r, vidx[t]] = 1.0
        Xv = np.zeros((max(len(vocab), 1), len(proto_ids)), dtype=np.float32)
        for c, s in enumerate(tr_sets):
            for t in s:
                Xv[vidx[t], c] = 1.0
        inter = M @ Xv
        lq = M.sum(axis=1, keepdims=True)
        lp = Xv.sum(axis=0, keepdims=True)
        jac = (inter / np.maximum(lq + lp - inter, 1.0)).astype(np.float32)

    idx_sel = []
    for s in range(0, len(va), 128):
        b = va[s:s + 128]
        sim = Xpn[b] @ proto_emb.T
        dom_sim = probs[b] @ proto_dom.T
        score = sim + args.domain_weight * dom_sim
        if proto_raw is not None:
            score = score + raw_weight * ((Xs[b] / (np.linalg.norm(Xs[b], axis=1, keepdims=True) + 1e-9)) @ proto_raw.T)
        if jac is not None:
            score = score + lex_weight * jac[s:s + 128]
        idx_sel.append(proto_ids[score.argmax(axis=1)])
    idx_sel = np.concatenate(idx_sel)

    feats = load_preview_feats(args.previews_dir, splits, ids)
    fn = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    v_img, r_img = feats[va], feats[idx_sel]
    img_mae = float(np.abs(v_img - r_img).mean())
    ca = v_img - v_img.mean(1, keepdims=True)
    cb = r_img - r_img.mean(1, keepdims=True)
    img_cos = float(((ca * cb).sum(1) / (np.linalg.norm(ca, axis=1) *
                                         np.linalg.norm(cb, axis=1) + 1e-8)).mean())
    wset = [set(n.lower().split()) for n in names]
    tok_hit = float(np.mean([
        len(wset[va[i]] & wset[idx_sel[i]]) / max(len(wset[va[i]]), 1)
        for i in range(len(va))]))
    exact = float(np.mean([names[va[i]] == names[idx_sel[i]] for i in range(len(va))]))
    dom_match = float(np.mean([sources[va[i]] == sources[idx_sel[i]] for i in range(len(va))]))
    metrics = {
        "img_mae": img_mae,
        "img_centered_cosine": img_cos,
        "name_token_recall": tok_hit,
        "name_exact_match": exact,
        "source_match": dom_match,
    }
    print(json.dumps(metrics, indent=2), flush=True)

    report = {
        "head_type": "svg_prototype_memory",
        "train": int(len(tr)),
        "val": int(len(va)),
        "input_dim": 2560,
        "proj_dim": proj_dim_used,
        "proj_mode": args.proj_mode,
        "n_proto": int(len(proto_ids)),
        "n_domains": int(len(uniq_domains)),
        "domain_weight": args.domain_weight,
        "raw_weight": raw_weight,
        "lex_weight": lex_weight,
        "domain_clf_val_acc": dom_acc,
        "seed": args.seed,
        "val_metrics": metrics,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_report)), exist_ok=True)
    with open(args.out_report, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", args.out_report)
    if args.out_pred:
        pos = {int(p): k for k, p in enumerate(proto_ids)}
        np.savez(args.out_pred,
                 ids=np.asarray([ids[i] for i in va], dtype=object),
                 proto_ids=np.asarray([proto_ids_list[pos[int(s)]] for s in idx_sel], dtype=object),
                 svg=np.asarray([svgs[s] for s in idx_sel], dtype=object))
        print("wrote", args.out_pred)

    from gguf import GGUFWriter
    blob_parts = []
    offs = [0]
    for i in proto_ids:
        b = svgs[i].encode("utf-8")
        blob_parts.append(b)
        offs.append(offs[-1] + len(b))
    blob = b"".join(blob_parts)
    print("proto svg blob %.2f MiB" % (len(blob) / 1048576.0), flush=True)
    w = GGUFWriter(args.out_head, arch="svg_head")
    w.add_uint32("svg.head_mode", 2)
    w.add_uint32("svg.input_dim", 2560)
    w.add_uint32("svg.proj_dim", proj_dim_used)
    w.add_uint32("svg.n_proto", int(len(proto_ids)))
    w.add_uint32("svg.n_domains", int(len(uniq_domains)))
    w.add_float32("svg.domain_weight", float(args.domain_weight))
    w.add_float32("svg.raw_weight", float(raw_weight))
    w.add_float32("svg.lex_weight", float(lex_weight))
    w.add_string("svg.description", "System-one SVG prototype-memory head on Qwen3.5-4B-3D-Coder hidden states")

    def put(name, arr):
        w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)))

    put("in_mean", in_mean)
    put("in_std", in_std)
    put("proj.weight", P)
    if proj_bias is not None:
        put("proj.bias", proj_bias)
    put("dom.weight", clf.weight.detach().cpu().numpy())
    put("dom.bias", clf.bias.detach().cpu().numpy())
    put("proto_emb", proto_emb)
    put("proto_dom", proto_dom)
    if proto_raw is not None:
        put("proto_raw", proto_raw)
    w.add_tensor("proto_svg", np.frombuffer(blob, dtype=np.int8))
    w.add_tensor("proto_svg_off", np.asarray(offs, dtype=np.float64))
    if lex_weight > 0.0:
        nparts = []
        noffs = [0]
        for i in proto_ids:
            nb = names[i].encode("utf-8")
            nparts.append(nb)
            noffs.append(noffs[-1] + len(nb))
        nblob = b"".join(nparts)
        w.add_tensor("proto_names", np.frombuffer(nblob, dtype=np.int8))
        w.add_tensor("proto_names_off", np.asarray(noffs, dtype=np.float64))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", args.out_head, "%.2f MiB" % (os.path.getsize(args.out_head) / 1048576.0))


if __name__ == "__main__":
    main()
