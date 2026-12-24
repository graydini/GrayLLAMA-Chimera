#!/usr/bin/env python3
"""Train the three.js scene head v2 (cross-attention slot decoder).

Schema v2 (see schema.md): 12 object slots x 23 + 21 scene = 297 values.
Object slots are canonical top-to-bottom part ranks; shape is classified
(8 classes), never regressed.  The head sees the full one-pass token hidden
states from the backbone, applies a fixed random linear projection (learned
inference applies the same matrix stored in the GGUF), and runs a small
cross-attention decoder with 13 learned queries (12 object slots + 1 global
scene query), with separate per-field heads for presence, type, position,
size, rotation, color, metalness, roughness and each scene field.

Continuous targets are standardized per dimension using train-split statistics
only.  Loss: presence BCE + shape cross entropy + SmoothL1 on normalized
continuous fields.  Validation metrics are reported per field.

Usage:
  python tools/threejs/train_head.py \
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

SHAPE_TYPES = ["box", "cylinder", "cone", "sphere", "torus", "polyhedron", "flat", "other"]
N_OBJECTS = 12
N_SHAPE = len(SHAPE_TYPES)
OBJ_DIM = 23
OBJ_CONT_DIM = 14
SCENE_OFF = N_OBJECTS * OBJ_DIM  # 276
SCENE_DIM = 21
TARGET_DIM = SCENE_OFF + SCENE_DIM  # 297
N_QUERIES = N_OBJECTS + 1
OBJ_REG = N_OBJECTS * OBJ_CONT_DIM  # 168
SCENE_REG = 22
REG_DIM = OBJ_REG + SCENE_REG       # 190


def decode_targets(targets):
    t = np.asarray(targets, dtype=np.float32)
    n = t.shape[0]
    pres = np.zeros((n, N_OBJECTS), dtype=np.float32)
    typ = np.zeros((n, N_OBJECTS), dtype=np.int64)
    reg = np.zeros((n, REG_DIM), dtype=np.float32)
    for i in range(N_OBJECTS):
        s = t[:, i * OBJ_DIM:(i + 1) * OBJ_DIM]
        pres[:, i] = s[:, 0]
        typ[:, i] = np.argmax(s[:, 1:1 + N_SHAPE], axis=1)
        reg[:, i * OBJ_CONT_DIM:(i + 1) * OBJ_CONT_DIM] = s[:, 1 + N_SHAPE:OBJ_DIM]
    sc = t[:, SCENE_OFF:SCENE_OFF + SCENE_DIM]
    so = OBJ_REG
    reg[:, so + 0:so + 3] = sc[:, 0:3]           # bg
    reg[:, so + 3] = np.sin(sc[:, 3])            # az sin
    reg[:, so + 4] = np.cos(sc[:, 3])            # az cos
    reg[:, so + 5:so + 8] = sc[:, 4:7]           # el, dist, fov
    reg[:, so + 8:so + 11] = sc[:, 7:10]         # target
    reg[:, so + 11:so + 14] = sc[:, 10:13]       # dir
    reg[:, so + 14:so + 17] = sc[:, 13:16]       # lcolor
    reg[:, so + 17] = sc[:, 16]                  # lint
    reg[:, so + 18:so + 21] = sc[:, 17:20]       # acolor
    reg[:, so + 21] = sc[:, 20]                  # aint
    return pres, typ, reg


def reg_weights():
    w = np.ones(REG_DIM, dtype=np.float32)
    ow = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 0.3, 0.3],
                  dtype=np.float32)
    for i in range(N_OBJECTS):
        w[i * OBJ_CONT_DIM:(i + 1) * OBJ_CONT_DIM] = ow
    sw = np.array([
        1.0, 1.0, 1.0,        # bg
        1.0, 1.0,             # az sin/cos
        1.0, 1.0, 1.0,        # el, dist, fov
        1.0, 1.0, 1.0,        # target
        0.5, 0.5, 0.5,        # dir
        1.0, 1.0, 1.0,        # lcol
        0.5,                  # lint
        1.0, 1.0, 1.0,        # acol
        0.5,                  # aint
    ], dtype=np.float32)
    w[OBJ_REG:OBJ_REG + SCENE_REG] = sw
    return w


class DecoderLayer(nn.Module):
    def __init__(self, d, tok_dim, ff):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.cross_q = nn.Linear(d, d)
        self.cross_k = nn.Linear(tok_dim, d)
        self.cross_v = nn.Linear(tok_dim, d)
        self.cross_o = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.self_q = nn.Linear(d, d)
        self.self_k = nn.Linear(d, d)
        self.self_v = nn.Linear(d, d)
        self.self_o = nn.Linear(d, d)
        self.norm3 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)

    def forward(self, q, tok, mask, scale):
        # q: [B, nq, d], tok: [B, T, tok_dim], mask: [B, T] bool
        qn = self.norm1(q)
        Q = self.cross_q(qn)
        K = self.cross_k(tok)
        V = self.cross_v(tok)
        scores = torch.bmm(Q, K.transpose(1, 2)) * scale
        scores = scores.masked_fill(~mask[:, None, :], -1e9)
        attn = torch.softmax(scores, dim=-1)
        q = q + self.cross_o(torch.bmm(attn, V))
        qn = self.norm2(q)
        Qs = self.self_q(qn)
        Ks = self.self_k(qn)
        Vs = self.self_v(qn)
        scores = torch.bmm(Qs, Ks.transpose(1, 2)) * scale
        q = q + self.self_o(torch.bmm(torch.softmax(scores, dim=-1), Vs))
        qn = self.norm3(q)
        q = q + self.ff2(F.gelu(self.ff1(qn)))
        return q


class SceneHeadV2(nn.Module):
    def __init__(self, proj_dim=256, d=192, ff=384, depth=2, dropout=0.0):
        super().__init__()
        self.proj_dim = proj_dim
        self.d = d
        self.tok_norm = nn.LayerNorm(proj_dim)
        self.query = nn.Parameter(torch.randn(N_QUERIES, d) * 0.02)
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(DecoderLayer(d, proj_dim, ff))
        # object heads (shared across slots; slot role comes from learned query index)
        self.pres = nn.Linear(d, 1)
        self.shape_head = nn.Linear(d, N_SHAPE)
        self.pos = nn.Linear(d, 3)
        self.size = nn.Linear(d, 3)
        self.rot = nn.Linear(d, 3)
        self.color = nn.Linear(d, 3)
        self.metal = nn.Linear(d, 1)
        self.rough = nn.Linear(d, 1)
        # global scene heads
        self.bg = nn.Linear(d, 3)
        self.cam_az = nn.Linear(d, 2)
        self.cam_el = nn.Linear(d, 1)
        self.cam_dist = nn.Linear(d, 1)
        self.cam_fov = nn.Linear(d, 1)
        self.cam_target = nn.Linear(d, 3)
        self.dir = nn.Linear(d, 3)
        self.lcol = nn.Linear(d, 3)
        self.lint = nn.Linear(d, 1)
        self.acol = nn.Linear(d, 3)
        self.aint = nn.Linear(d, 1)
        self.dropout = nn.Dropout(dropout)
        self.inp_dropout = nn.Dropout(dropout)

    def forward(self, tokens, mask):
        # tokens: [B, T, proj_dim] already linearly projected hidden states
        B = tokens.shape[0]
        x = self.inp_dropout(self.tok_norm(tokens))
        q = self.query.unsqueeze(0).expand(B, N_QUERIES, self.d)
        scale = 1.0 / math.sqrt(self.d)
        for layer in self.layers:
            q = layer(q, x, mask, scale)
        h = self.dropout(q)
        obj = h[:, :N_OBJECTS]
        g = h[:, N_OBJECTS]
        pres_logit = self.pres(obj).squeeze(-1)
        type_logit = self.shape_head(obj)
        obj_cont = torch.cat([
            self.pos(obj), self.size(obj), self.rot(obj), self.color(obj),
            self.metal(obj), self.rough(obj),
        ], dim=-1)  # [B,12,14]
        scene_cont = torch.cat([
            self.bg(g), self.cam_az(g), self.cam_el(g), self.cam_dist(g),
            self.cam_fov(g), self.cam_target(g), self.dir(g), self.lcol(g),
            self.lint(g), self.acol(g), self.aint(g),
        ], dim=-1)  # [B,22]
        reg = torch.cat([obj_cont.reshape(B, -1), scene_cont], dim=-1)
        return pres_logit, type_logit, reg


def export_name(key):
    if key == "query":
        return "query.emb"
    if key.startswith("tok_norm."):
        return "toknorm." + key[len("tok_norm."):]
    if key.startswith("layers."):
        parts = key.split(".")
        layer, rest = parts[1], parts[2:]
        seg = rest[0]
        seg_map = {
            "cross_q": "cross.q", "cross_k": "cross.k",
            "cross_v": "cross.v", "cross_o": "cross.o",
            "self_q": "self.q", "self_k": "self.k",
            "self_v": "self.v", "self_o": "self.o",
        }
        seg = seg_map.get(seg, seg)
        return "layers.%s.%s.%s" % (layer, seg, ".".join(rest[1:]))
    if key.startswith("shape_head."):
        return "head.type." + key[len("shape_head."):]
    return "head." + key


def compute_metrics(pres_logit, type_logit, reg_pred, targets, reg_mean, reg_std):
    out = {}
    pres_true, typ_true, reg_true = decode_targets(targets)
    pres_true_t = torch.from_numpy(pres_true)
    typ_true_t = torch.from_numpy(typ_true)
    reg_true_t = torch.from_numpy(reg_true)
    p = (torch.sigmoid(pres_logit) > 0.5).float()
    out["presence_acc"] = float((p == pres_true_t).float().mean())
    out["presence_exact"] = float((p == pres_true_t).all(dim=1).float().mean())
    out["predicted_objects_mean"] = float(p.sum(dim=1).mean())
    out["target_objects_mean"] = float(pres_true_t.sum(dim=1).mean())
    tpred = type_logit.argmax(dim=-1)
    present = pres_true_t > 0.5
    out["shape_acc_present"] = float((tpred[present] == typ_true_t[present]).float().mean()) if present.any() else 0.0
    out["shape_acc_all"] = float((tpred == typ_true_t).float().mean())
    # per-class recall on present target slots
    rec = {}
    for ci, name in enumerate(SHAPE_TYPES):
        m = present & (typ_true_t == ci)
        if m.any():
            rec[name] = {"count": int(m.sum()), "recall": float((tpred[m] == ci).float().mean())}
        else:
            rec[name] = {"count": 0, "recall": 0.0}
    out["shape_recall_present"] = rec

    pred = (reg_pred * torch.from_numpy(reg_std) + torch.from_numpy(reg_mean)).numpy()
    tgt = reg_true
    pres_np = pres_true
    field_defs = [
        ("pos", 0, 3), ("size", 3, 3), ("rot", 6, 3),
        ("color", 9, 3), ("metal", 12, 1), ("rough", 13, 1),
    ]
    for name, off, n in field_defs:
        errs = []
        for i in range(N_OBJECTS):
            m = pres_np[:, i] > 0.5
            if m.any():
                a = pred[m, i * OBJ_CONT_DIM + off:i * OBJ_CONT_DIM + off + n]
                b = tgt[m, i * OBJ_CONT_DIM + off:i * OBJ_CONT_DIM + off + n]
                errs.append(np.abs(a - b))
        if errs:
            e = np.concatenate(errs, axis=0)
            out[name + "_mae"] = float(e.mean())
            out[name + "_rmse"] = float(np.sqrt((e ** 2).mean()))
        else:
            out[name + "_mae"] = 0.0
            out[name + "_rmse"] = 0.0
    so = OBJ_REG
    out["bg_mae"] = float(np.abs(pred[:, so:so + 3] - tgt[:, so:so + 3]).mean())
    az_pred = np.arctan2(pred[:, so + 3], pred[:, so + 4])
    az_tgt = np.arctan2(tgt[:, so + 3], tgt[:, so + 4])
    daz = np.abs(np.remainder(az_pred - az_tgt + math.pi, 2 * math.pi) - math.pi)
    out["cam_az_mae_deg"] = float(daz.mean() * 180.0 / math.pi)
    out["cam_el_mae"] = float(np.abs(pred[:, so + 5] - tgt[:, so + 5]).mean())
    out["cam_dist_rel_mae"] = float((np.abs(pred[:, so + 6] - tgt[:, so + 6]) /
                                     (np.abs(tgt[:, so + 6]) + 1e-6)).mean())
    out["cam_fov_mae"] = float(np.abs(pred[:, so + 7] - tgt[:, so + 7]).mean())
    out["cam_target_mae"] = float(np.abs(pred[:, so + 8:so + 11] - tgt[:, so + 8:so + 11]).mean())
    out["dir_mae"] = float(np.abs(pred[:, so + 11:so + 14] - tgt[:, so + 11:so + 14]).mean())
    out["lcol_mae"] = float(np.abs(pred[:, so + 14:so + 17] - tgt[:, so + 14:so + 17]).mean())
    out["lint_mae"] = float(np.abs(pred[:, so + 17] - tgt[:, so + 17]).mean())
    out["acol_mae"] = float(np.abs(pred[:, so + 18:so + 21] - tgt[:, so + 18:so + 21]).mean())
    out["aint_mae"] = float(np.abs(pred[:, so + 21] - tgt[:, so + 21]).mean())
    out["reg_mse_normalized"] = float(F.mse_loss(reg_pred, reg_true_t).item())
    out["reg_l1_normalized"] = float(F.l1_loss(reg_pred, reg_true_t).item())
    return out


def vectorize_predictions(pres_logit, type_logit, reg_pred, reg_mean, reg_std):
    """Turn model outputs into schema-v2 vectors for render_scene.py --pred-npz."""
    pres = (torch.sigmoid(pres_logit) > 0.5).numpy()
    typ = type_logit.argmax(dim=-1).numpy()
    reg = (reg_pred * torch.from_numpy(reg_std) + torch.from_numpy(reg_mean)).numpy()
    n = reg.shape[0]
    out = np.zeros((n, TARGET_DIM), dtype=np.float32)
    for b in range(n):
        for i in range(N_OBJECTS):
            if not pres[b, i]:
                continue
            off = i * OBJ_DIM
            out[b, off] = 1.0
            out[b, off + 1 + typ[b, i]] = 1.0
            cont = reg[b, i * OBJ_CONT_DIM:(i + 1) * OBJ_CONT_DIM].copy()
            cont[0:3] = cont[0:3]                 # pos
            cont[3:6] = np.maximum(cont[3:6], 0.002)  # size
            cont[9:12] = np.clip(cont[9:12], 0.0, 1.0)
            cont[12] = np.clip(cont[12], 0.0, 1.0)
            cont[13] = np.clip(cont[13], 0.0, 1.0)
            out[b, off + 1 + N_SHAPE:off + OBJ_DIM] = cont
        so = OBJ_REG
        sr = reg[b, so:so + SCENE_REG]
        sc = np.zeros(SCENE_DIM, dtype=np.float32)
        sc[0:3] = np.clip(sr[0:3], 0.0, 1.0)
        sc[3] = math.atan2(float(sr[3]), float(sr[4]))
        sc[4] = float(sr[5])
        sc[5] = max(float(sr[6]), 0.05)
        sc[6] = float(sr[7])
        sc[7:10] = sr[8:11]
        dirv = sr[11:14]
        dn = float(np.linalg.norm(dirv))
        sc[10:13] = dirv / dn if dn > 1e-6 else np.array([0.0, 1.0, 0.0])
        sc[13:16] = np.clip(sr[14:17], 0.0, 1.0)
        sc[16] = float(sr[17])
        sc[17:20] = np.clip(sr[18:21], 0.0, 1.0)
        sc[20] = float(sr[21])
        out[b, SCENE_OFF:SCENE_OFF + SCENE_DIM] = sc
    return out


def load_projected_tokens(hidden_path, proj_dim, input_dim, seed, cache_path=""):
    hi = np.load(hidden_path, allow_pickle=True)
    ids = [str(x) for x in hi["ids"]]
    lengths = np.asarray(hi["lengths"], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lengths)])
    if cache_path and os.path.exists(cache_path):
        cd = np.load(cache_path)
        if (int(cd["proj_dim"]) == proj_dim and int(cd["input_dim"]) == input_dim and
                int(cd["seed"]) == seed and np.array_equal(cd["ids"], np.asarray(ids))):
            print("loaded projected token cache", cache_path, flush=True)
            rs = np.random.RandomState(seed)
            P = (rs.randn(proj_dim, input_dim).astype(np.float32) / math.sqrt(input_dim))
            return ids, offs, np.asarray(cd["proj"], dtype=np.float32), P
    rs = np.random.RandomState(seed)
    P = (rs.randn(proj_dim, input_dim).astype(np.float32) / math.sqrt(input_dim))
    H = np.asarray(hi["hidden"], dtype=np.float32)
    N = H.shape[0]
    proj = np.empty((N, proj_dim), dtype=np.float32)
    t0 = time.time()
    chunk = 16384
    for start in range(0, N, chunk):
        h = torch.from_numpy(H[start:start + chunk])
        proj[start:start + chunk] = (h @ torch.from_numpy(P).t()).numpy()
    print("projected %d tokens to %d dim in %.1fs" % (N, proj_dim, time.time() - t0), flush=True)
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        np.savez(cache_path, proj=proj, ids=np.asarray(ids),
                 proj_dim=np.asarray([proj_dim], dtype=np.int32),
                 input_dim=np.asarray([input_dim], dtype=np.int32),
                 seed=np.asarray([seed], dtype=np.int32))
    return ids, offs, proj, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--out-head", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--out-pred")
    ap.add_argument("--proj-dim", type=int, default=256)
    ap.add_argument("--hidden-dim", type=int, default=192)
    ap.add_argument("--ff-dim", type=int, default=384)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--tune-split", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--proj-cache", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))

    sc = np.load(args.scenes, allow_pickle=True)
    ids = [str(x) for x in sc["ids"]]
    splits = np.asarray([str(s) for s in sc["splits"]])
    targets_all = np.asarray(sc["targets"], dtype=np.float32)
    if targets_all.shape[1] != TARGET_DIM:
        raise SystemExit("scenes target dim %d != expected %d (schema v2)" % (targets_all.shape[1], TARGET_DIM))
    hid_ids, offs, proj, P = load_projected_tokens(
        args.hidden, args.proj_dim, 2560, args.seed, args.proj_cache)
    if hid_ids != ids:
        idx = {h: i for i, h in enumerate(hid_ids)}
        order = [idx[i] for i in ids]
    else:
        order = list(range(len(ids)))
    tr_all = np.where(splits == "train")[0]
    va = np.where(splits == "validation")[0]
    if len(tr_all) == 0 or len(va) == 0:
        raise SystemExit("need train and validation rows (got train=%d val=%d)" % (len(tr_all), len(va)))
    # internal tune split for epoch/checkpoint selection; the validation split is
    # never used for training or model selection.
    if args.tune_split > 0 and len(tr_all) > args.tune_split + 50:
        rng = np.random.RandomState(12345)
        perm_all = rng.permutation(len(tr_all))
        tune = np.sort(tr_all[perm_all[:args.tune_split]])
        tr = np.sort(tr_all[perm_all[args.tune_split:]])
    else:
        tune = np.array([], dtype=np.int64)
        tr = tr_all
    print("train", len(tr), "tune", len(tune), "val", len(va), "targets", targets_all.shape, flush=True)

    pres, typ, reg = decode_targets(targets_all)
    reg_mean = reg[tr].mean(axis=0)
    reg_std = np.maximum(reg[tr].std(axis=0), 1e-4)
    reg_norm = ((reg - reg_mean) / reg_std).astype(np.float32)
    pres_t = torch.from_numpy(pres)
    typ_t = torch.from_numpy(typ)
    reg_t = torch.from_numpy(reg_norm)
    w_reg = torch.from_numpy(reg_weights())

    model = SceneHeadV2(args.proj_dim, args.hidden_dim, args.ff_dim, args.depth, args.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    n_params = sum(p.numel() for p in model.parameters())
    print("head params", n_params, "proj_dim", args.proj_dim, "d", args.hidden_dim,
          "ff", args.ff_dim, "depth", args.depth, flush=True)

    def make_batch(indices):
        lens = [int(offs[order[i] + 1] - offs[order[i]]) for i in indices]
        maxL = max(lens)
        B = len(indices)
        tok = torch.zeros((B, maxL, args.proj_dim), dtype=torch.float32)
        mask = torch.zeros((B, maxL), dtype=torch.bool)
        for j, i in enumerate(indices):
            o = order[i]
            a, b = int(offs[o]), int(offs[o + 1])
            tok[j, :b - a] = torch.from_numpy(proj[a:b])
            mask[j, :b - a] = True
        return tok, mask

    t0 = time.time()
    best_loss = None
    best_epoch = 0
    best_state = None
    for ep in range(args.epochs):
        model.train()
        perm = np.random.permutation(tr)
        tot = 0.0
        nb = 0
        for start in range(0, len(perm), args.batch):
            b = perm[start:start + args.batch]
            tok, mask = make_batch(b)
            pl, tl, rl = model(tok, mask)
            loss_pres = F.binary_cross_entropy_with_logits(pl, pres_t[b])
            loss_type = F.cross_entropy(tl.reshape(-1, N_SHAPE), typ_t[b].reshape(-1))
            diff = F.smooth_l1_loss(rl, reg_t[b], beta=0.1, reduction="none")
            loss_reg = (diff * w_reg).mean()
            loss = 0.2 * loss_pres + 1.0 * loss_type + loss_reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.item())
            nb += 1
        sched.step()
        model.eval()
        eval_idx = tune if len(tune) > 0 else va
        with torch.no_grad():
            pls, tls, rls = [], [], []
            for s in range(0, len(eval_idx), 64):
                b = eval_idx[s:s + 64]
                tok, mask = make_batch(b)
                pl, tl, rl = model(tok, mask)
                pls.append(pl); tls.append(tl); rls.append(rl)
            pl = torch.cat(pls); tl = torch.cat(tls); rl = torch.cat(rls)
            eloss = float(0.2 * F.binary_cross_entropy_with_logits(pl, pres_t[eval_idx]) +
                          F.cross_entropy(tl.reshape(-1, N_SHAPE), typ_t[eval_idx].reshape(-1)) +
                          (F.smooth_l1_loss(rl, reg_t[eval_idx], beta=0.1, reduction="none") * w_reg).mean())
        if best_loss is None or eloss < best_loss:
            best_loss = eloss
            best_epoch = ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep == args.epochs - 1 or ep % 5 == 4:
            print("epoch %d loss %.4f tune %.4f best %.4f@%d (%.0fs)" % (
                ep + 1, tot / max(nb, 1), eloss, best_loss, best_epoch, time.time() - t0), flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    pls, tls, rls = [], [], []
    with torch.no_grad():
        for s in range(0, len(va), 64):
            b = va[s:s + 64]
            tok, mask = make_batch(b)
            pl, tl, rl = model(tok, mask)
            pls.append(pl); tls.append(tl); rls.append(rl)
    pl = torch.cat(pls); tl = torch.cat(tls); rl = torch.cat(rls)
    m = compute_metrics(pl, tl, rl, targets_all[va], reg_mean, reg_std)
    print(json.dumps(m, indent=2))
    report = {
        "schema_version": 2,
        "train": int(len(tr)),
        "tune": int(len(tune)),
        "val": int(len(va)),
        "best_epoch": int(best_epoch),
        "best_tune_loss": float(best_loss) if best_loss is not None else None,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "lr": args.lr,
        "seed": args.seed,
        "input_dim": 2560,
        "proj_dim": args.proj_dim,
        "hidden_dim": args.hidden_dim,
        "ff_dim": args.ff_dim,
        "depth": args.depth,
        "n_queries": N_QUERIES,
        "n_objects": N_OBJECTS,
        "n_shape": N_SHAPE,
        "obj_dim": OBJ_DIM,
        "scene_dim": SCENE_DIM,
        "target_dim": TARGET_DIM,
        "reg_dim": REG_DIM,
        "n_params": int(n_params),
        "epochs": args.epochs,
        "hidden_source": os.path.abspath(args.hidden),
        "scenes": os.path.abspath(args.scenes),
        "val_metrics": m,
        "target_stats": {
            "mean": [float(v) for v in reg_mean],
            "std": [float(v) for v in reg_std],
        },
        "schema": {
            "n_objects": N_OBJECTS, "shape_types": SHAPE_TYPES, "obj_dim": OBJ_DIM,
            "obj_cont_dim": OBJ_CONT_DIM, "scene_dim": SCENE_DIM,
            "target_dim": TARGET_DIM, "reg_dim": REG_DIM,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_report)), exist_ok=True)
    with open(args.out_report, "w") as f:
        json.dump(report, f, indent=2)
    print("wrote", args.out_report)

    if args.out_pred:
        pred_t = vectorize_predictions(pl, tl, rl, reg_mean, reg_std)
        np.savez(args.out_pred, ids=np.asarray([ids[i] for i in va]),
                 targets=pred_t)
        print("wrote", args.out_pred)

    # ---- GGUF export for the native C++ scene head ----
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "gguf-py"))
    from gguf import GGUFWriter
    w = GGUFWriter(args.out_head, arch="threejs_scene_head")
    w.add_uint32("threejs.schema_version", 2)
    w.add_uint32("threejs.input_dim", 2560)
    w.add_uint32("threejs.proj_dim", args.proj_dim)
    w.add_uint32("threejs.hidden_dim", args.hidden_dim)
    w.add_uint32("threejs.ff_dim", args.ff_dim)
    w.add_uint32("threejs.depth", args.depth)
    w.add_uint32("threejs.n_queries", N_QUERIES)
    w.add_uint32("threejs.n_objects", N_OBJECTS)
    w.add_uint32("threejs.n_shape", N_SHAPE)
    w.add_uint32("threejs.obj_dim", OBJ_DIM)
    w.add_uint32("threejs.scene_dim", SCENE_DIM)
    w.add_uint32("threejs.target_dim", TARGET_DIM)
    w.add_uint32("threejs.reg_dim", REG_DIM)
    w.add_string("threejs.description", "System-one three.js scene head v2 (slot cross-attention decoder) on Qwen3.5-4B-3D-Coder hidden states")
    w.add_tensor("inp.weight", np.ascontiguousarray(P.astype(np.float32)))
    w.add_tensor("reg_mean", np.ascontiguousarray(reg_mean.astype(np.float32)))
    w.add_tensor("reg_std", np.ascontiguousarray(reg_std.astype(np.float32)))
    sd = model.state_dict()
    names = []
    for key, tensor in sd.items():
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy().astype(np.float32))
        gname = export_name(key)
        names.append(gname)
        w.add_tensor(gname, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", args.out_head, "%.2f MiB" % (os.path.getsize(args.out_head) / 1048576.0),
          "tensors", len(names))


if __name__ == "__main__":
    main()
