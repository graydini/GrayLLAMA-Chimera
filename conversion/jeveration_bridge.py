#!/usr/bin/env python3
"""Fit a Jeveration hidden-width bridge between a backbone and the Qwen3.5-4B head.

The Jeveration image head expects 2560-wide hidden states.  A different backbone with
width D can use it through two affine maps:
  bridge.tail.weight  (D x 2560): Jeveration tail embedding -> backbone input space
  bridge.out.weight   (2560 x D): backbone final hidden state -> Jeveration head space
with optional biases so the full map is y = mu_y + (x - mu_x) @ W.

Collect final hidden states for the same prompts from the Qwen3.5-4B+LoRA teacher and
the target backbone with llama-server's /embeddings endpoint (--embeddings --pooling none).
The collector asks /tokenize with the same special-token flags as /embeddings and with
pieces, so prompts tokenized differently (SentencePiece vs byte-level BPE) can be aligned
over shared UTF-8 byte-end boundaries (the PlatoKeys calibrate_comfy.py pairing).

Fit the two directions with closed-form PlatoKeys-style maps: centered Ridge,
variance-matched Ridge, orthogonal Procrustes (least-squares scale or variance match),
and PCA-Procrustes over the top-`--pca-dim` principal subspaces.  All sufficient
statistics and solves run in float64; the exported weights are Q8_0 and the biases are F32.

Usage:
  python conversion/jeveration_bridge.py collect --url http://host:port --out qwen.npz
  python conversion/jeveration_bridge.py collect --url http://host:port --out target.npz
  python conversion/jeveration_bridge.py fit --teacher qwen.npz --target target.npz \
      --out jeveration-bridge.gguf --method ridge --val-fraction 0.1
"""
import argparse
import json
import math
import os
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def default_prompts():
    subjects = [
        "red apple", "sleeping tabby cat", "stone cottage", "white sailboat",
        "snowy mountain", "old oak tree", "vintage bicycle", "blue ceramic vase",
        "golden retriever puppy", "majestic lion", "lone pine tree", "cozy wooden cabin",
        "hot air balloon", "steaming cup of coffee", "wooden bridge", "mushroom house",
        "rocket ship", "astronaut in a spacesuit", "friendly dragon", "robotic arm",
        "city skyline at night", "fresh flower bouquet", "tall waterfall", "red lighthouse",
        "knight in shining armor", "glowing jellyfish", "fox in the snow", "flower garden",
        "old sailing ship", "vintage red car", "red barn", "porcelain tea set",
        "quiet library interior", "bowl of colorful fruit", "small fishing boat",
        "mountain cabin", "golden sunset over the ocean", "vintage typewriter",
        "colorful parrot", "glass greenhouse", "autumn forest path", "white swan",
        "wooden rowboat", "mysterious castle", "basket of fresh vegetables",
        "snow covered pine trees", "bright sunflower field", "milk and cookies",
        "ornate pocket watch", "train in the mountains", "small waterfall",
        "graffiti covered brick wall", "warm campfire", "penguin on an iceberg",
    ]
    settings = [
        "on a wooden table", "in a sunny meadow", "by a calm lake at sunrise",
        "in a misty forest", "on a cobblestone street", "under a starry night sky",
        "in a quiet kitchen", "beside a rainy window", "on a sandy beach",
        "in a mountain valley", "in a busy market", "in a snowy village",
    ]
    out = []
    for subject in subjects:
        for setting in settings[:6]:
            out.append(f"a picture of a {subject} {setting}")
    for subject in subjects[:36]:
        for setting in settings[6:]:
            out.append(f"a {subject} {setting}, detailed, realistic")
    return out


def _post_json(url, body, timeout=180):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def _tokenize_with_pieces(base, prompt):
    # /embeddings tokenizes with add_special=true and parse_special=true
    # (tools/server/server-context.cpp handle_embeddings_impl), so mirror those flags
    # or a BOS-adding tokenizer (Nanbeige) returns one more hidden row than token ids.
    res = _post_json(
        base + "/tokenize",
        {"content": prompt, "add_special": True, "parse_special": True, "with_pieces": True},
    )
    items = res.get("tokens", [])
    if not items:
        return [], []
    if isinstance(items[0], dict):
        ids = []
        pieces = []
        for item in items:
            ids.append(int(item["id"]))
            piece = item.get("piece", "")
            if isinstance(piece, list):
                pieces.append(bytes(int(b) for b in piece))
            elif isinstance(piece, str):
                pieces.append(piece.encode("utf-8"))
            elif piece is None:
                pieces.append(b"")
            else:
                raise SystemExit("unexpected token piece %r" % (piece,))
        return ids, pieces
    return [int(tok) for tok in items], None


def _looks_like_control_piece(piece):
    if not piece:
        return True
    return ((piece.startswith(b"<") and piece.endswith(b">"))
            or (piece.startswith(b"[") and piece.endswith(b"]")))


def _pieces_to_spans(prompt, pieces):
    """Map token pieces to byte spans in the prompt; BOS/EOS/control tokens get empty spans."""
    raw = prompt.encode("utf-8")

    def assign(pcs):
        starts = []
        ends = []
        pos = 0
        for piece in pcs:
            if not piece:
                starts.append(pos)
                ends.append(pos)
                continue
            matched = None
            if raw.startswith(piece, pos):
                matched = piece
            elif piece.startswith(b" "):
                # SentencePiece add_space_prefix adds one synthetic leading space to the
                # first text piece; drop one (or all leading) spaces to map into prompt bytes.
                for cand in (piece[1:], piece.lstrip(b" ")):
                    if cand and raw.startswith(cand, pos):
                        matched = cand
                        break
            if matched is not None:
                starts.append(pos)
                ends.append(pos + len(matched))
                pos += len(matched)
                continue
            if _looks_like_control_piece(piece):
                starts.append(pos)
                ends.append(pos)
                continue
            if pos == 0 or pos == len(raw):
                starts.append(pos)
                ends.append(pos)
                continue
            return None
        if pos != len(raw):
            return None
        return starts, ends

    result = assign(pieces)
    if result is None:
        # Some SentencePiece tokens expose the word marker as U+2581 instead of a space.
        normalized = [p.replace(b"\xe2\x96\x81", b" ") for p in pieces]
        result = assign(normalized)
    if result is None:
        raise SystemExit(
            "token pieces do not map onto prompt bytes for %r; cannot build UTF-8 token spans "
            "(first pieces: %r)" % (prompt[:80], [p[:24] for p in pieces[:6]])
        )
    return result


def collect(args):
    base = args.url.rstrip("/")
    prompts = default_prompts() if args.prompts is None else [
        line.strip() for line in open(args.prompts, encoding="utf-8") if line.strip()
    ]
    if args.include_chat:
        prompts = prompts + [
            "<|im_start|>user\nGenerate an image: " + p + "<|im_end|>\n<|im_start|>assistant\n"
            for p in prompts
        ]
    if args.batch <= 0:
        raise SystemExit("--batch must be positive")
    if not prompts:
        raise SystemExit("no prompts to collect")
    flat = []
    lengths = []
    token_ids = []
    width = None
    span_starts = []
    span_ends = []
    byte_lengths = []
    spans_ok = True
    for start in range(0, len(prompts), args.batch):
        batch = prompts[start:start + args.batch]
        res = _post_json(base + "/embeddings", {"input": batch, "pooling": "none"})
        if not isinstance(res, list) or len(res) != len(batch):
            raise SystemExit("unexpected /embeddings response")
        for prompt, item in zip(batch, res):
            emb = item["embedding"]
            ids, pieces = _tokenize_with_pieces(base, prompt)
            if pieces is None:
                spans_ok = False
                starts = ends = None
            else:
                starts, ends = _pieces_to_spans(prompt, pieces)
            rows = np.asarray(emb, dtype=np.float32)
            if rows.ndim != 2 or rows.shape[0] != len(ids):
                raise SystemExit(
                    "embedding rows %s != token count %d for prompt %r"
                    % (rows.shape, len(ids), prompt)
                )
            if width is None:
                width = int(rows.shape[1])
            elif rows.shape[1] != width:
                raise SystemExit("embedding width %d != expected %d" % (rows.shape[1], width))
            flat.append(rows)
            lengths.append(len(ids))
            token_ids.extend(ids)
            byte_lengths.append(len(prompt.encode("utf-8")))
            if starts is not None:
                span_starts.extend(starts)
                span_ends.extend(ends)
        print("collected %d/%d prompts" % (min(start + len(batch), len(prompts)), len(prompts)),
              flush=True)
    arrays = dict(
        hidden=np.concatenate(flat, axis=0),
        lengths=np.asarray(lengths, dtype=np.int32),
        token_ids=np.asarray(token_ids, dtype=np.int32),
        width=np.asarray([width], dtype=np.int32),
        prompts=np.asarray(prompts),
        byte_lengths=np.asarray(byte_lengths, dtype=np.int32),
    )
    if spans_ok and len(span_starts) == sum(lengths):
        arrays["token_starts"] = np.asarray(span_starts, dtype=np.int32)
        arrays["token_ends"] = np.asarray(span_ends, dtype=np.int32)
    else:
        print("warning: /tokenize did not return pieces for every prompt; token spans not saved",
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **arrays)
    total = sum(lengths)
    print("wrote %s: %d prompts, %d tokens, width %d (spans %s)" % (
        args.out, len(prompts), total, width, "yes" if "token_starts" in arrays else "no"))


class _Moments:
    """Float64 raw sufficient statistics for a paired (x -> y) dataset."""

    def __init__(self, in_dim, out_dim):
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.n = 0
        self.sx = np.zeros(self.in_dim, dtype=np.float64)
        self.sy = np.zeros(self.out_dim, dtype=np.float64)
        self.sxx = np.zeros((self.in_dim, self.in_dim), dtype=np.float64)
        self.sxy = np.zeros((self.in_dim, self.out_dim), dtype=np.float64)
        self.syy = np.zeros((self.out_dim, self.out_dim), dtype=np.float64)
        self.syy_sum = 0.0

    def add(self, x, y):
        if x.size == 0:
            return
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise SystemExit("paired hidden-state shapes do not match")
        if x.shape[1] != self.in_dim or y.shape[1] != self.out_dim:
            raise SystemExit("paired hidden-state widths do not match metadata")
        for start in range(0, x.shape[0], 1024):
            xd = np.asarray(x[start:start + 1024], dtype=np.float64)
            yd = np.asarray(y[start:start + 1024], dtype=np.float64)
            self.n += int(xd.shape[0])
            self.sx += xd.sum(axis=0)
            self.sy += yd.sum(axis=0)
            self.sxx += xd.T @ xd
            self.sxy += xd.T @ yd
            self.syy += yd.T @ yd
            self.syy_sum += float(np.sum(yd * yd))

    def centered(self):
        if self.n <= 0:
            raise SystemExit("no aligned token pairs to fit")
        xm = self.sx / float(self.n)
        ym = self.sy / float(self.n)
        mxx = self.sxx - float(self.n) * np.outer(xm, xm)
        mxy = self.sxy - float(self.n) * np.outer(xm, ym)
        myy = self.syy - float(self.n) * np.outer(ym, ym)
        mxx = 0.5 * (mxx + mxx.T)
        myy = 0.5 * (myy + myy.T)
        return xm, ym, mxx, mxy, myy


def _solve_spd(a, b):
    try:
        return np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(a, b, rcond=None)[0]


def _fit_from_moments(moments, method, ridge, pca_dim):
    xm, ym, mxx, mxy, myy = moments.centered()
    in_dim, out_dim = moments.in_dim, moments.out_dim
    myy_trace = max(float(np.trace(myy)), 0.0)
    mean_eig = float(np.trace(mxx)) / float(max(in_dim, 1))
    mean_eig = max(mean_eig, 1e-12)
    lam = max(float(ridge), 0.0) * mean_eig
    variance_match = method.endswith("_norm")
    info = {
        "method": method,
        "ridge": float(ridge),
        "variance_match": bool(variance_match),
        "effective_rank": int(min(in_dim, out_dim)),
    }
    if method in ("ridge", "ridge_norm"):
        a = _solve_spd(mxx + lam * np.eye(in_dim), mxy)
    elif method in ("procrustes", "procrustes_norm"):
        u, s, vt = np.linalg.svd(mxy, full_matrices=False)
        r = u @ vt
        den = float(np.sum(u * (mxx @ u)))
        if den <= 0.0:
            raise SystemExit("Procrustes denominator is zero; centered source has no variance")
        if variance_match:
            scale = math.sqrt(max(myy_trace, 0.0) / den)
        else:
            scale = float(np.sum(s)) / den
        a = max(scale, 0.0) * r
        info["singular_sum"] = float(np.sum(s))
    elif method in ("pca", "pca_norm"):
        k = max(1, min(int(pca_dim), min(in_dim, out_dim)))
        # PlatoKeys PCA-Procrustes: align the top-k principal subspaces of X and Y.
        _, qx_all = np.linalg.eigh(mxx)
        _, qy_all = np.linalg.eigh(myy)
        qx = qx_all[:, -k:]
        qy = qy_all[:, -k:]
        core = qx.T @ mxy @ qy
        u, s, vt = np.linalg.svd(core, full_matrices=False)
        r = (qx @ (u @ vt)) @ qy.T
        den = float(np.sum(qx * (mxx @ qx)))
        if den <= 0.0:
            raise SystemExit("PCA-Procrustes denominator is zero; centered source has no variance")
        if variance_match:
            a = r
        else:
            a = max(float(np.sum(s)) / den, 0.0) * r
        info["effective_rank"] = int(k)
        info["singular_sum"] = float(np.sum(s))
    else:
        raise SystemExit("unknown fit method: %s" % method)
    if variance_match:
        den = float(np.sum(a * (mxx @ a)))
        if den > 0.0 and myy_trace > 0.0:
            a = a * math.sqrt(myy_trace / den)
    b = ym - xm @ a
    return a, b, info, ym


def _fit_ridge(x, y, lam):
    """Backward-compatible ridge helper: returns (W [in, out], b [out]) float32."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    moments = _Moments(x.shape[1], y.shape[1])
    moments.add(x, y)
    w, b, _, _ = _fit_from_moments(moments, "ridge", lam, 0)
    return w.astype(np.float32), b.astype(np.float32)


def _metrics(pred, target, mu_y=None):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise SystemExit("metric tensor shapes do not match")
    if mu_y is None:
        mu_y = target.mean(axis=0)
    mu_y = np.asarray(mu_y, dtype=np.float64)
    eps = 1e-8
    diff = pred - target
    sse = float(np.sum(diff * diff))
    tmean = mu_y[None, :]
    sst = float(np.sum((target - tmean) ** 2))
    r2 = 1.0 - sse / sst if sst > eps else float("nan")
    rel_l2 = math.sqrt(sse / max(float(np.sum(target * target)), eps))
    npred = np.sqrt(np.sum(pred * pred, axis=1))
    ntgt = np.sqrt(np.sum(target * target, axis=1))
    tok_cos = float(np.mean(np.sum(pred * target, axis=1) / (npred * ntgt + eps)))
    # PlatoKeys centered cosine subtracts the fitted target mean mu_y from both sides.
    pc = pred - tmean
    tc = target - tmean
    npc = np.sqrt(np.sum(pc * pc, axis=1))
    ntc = np.sqrt(np.sum(tc * tc, axis=1))
    ctr_cos = float(np.mean(np.sum(pc * tc, axis=1) / (npc * ntc + eps)))
    norm_ratio = float(np.mean(npred / (ntgt + eps)))
    sp = pred.std(axis=0)
    st = target.std(axis=0)
    if float(sp.std()) > 0.0 and float(st.std()) > 0.0:
        channel_std_corr = float(np.corrcoef(sp, st)[0, 1])
    else:
        channel_std_corr = float("nan")
    ssd_dim = np.sum(diff * diff, axis=0)
    sst_dim = np.sum((target - tmean) ** 2, axis=0)
    valid = sst_dim > eps
    r2_per_dim = float(np.mean(1.0 - ssd_dim[valid] / sst_dim[valid])) if np.any(valid) else float("nan")
    return {
        "tokens": int(pred.shape[0]),
        "tok_cos": tok_cos,
        "ctr_cos": ctr_cos,
        "r2": r2,
        "r2_per_dim": r2_per_dim,
        "rel_l2": rel_l2,
        "norm_ratio": norm_ratio,
        "channel_std_corr": channel_std_corr,
    }


def _eval_key(w, b, x, y, mu_y=None):
    if x.shape[0] == 0:
        return None
    pred = np.asarray(x, dtype=np.float64) @ w + b
    return _metrics(pred, y, mu_y)


def _has_key(d, key):
    return key in (d.files if hasattr(d, "files") else d.keys())


def _validate_npz(d, label):
    files = set(d.files if hasattr(d, "files") else d.keys())
    for key in ("hidden", "lengths", "token_ids", "width"):
        if key not in files:
            raise SystemExit("%s npz is missing %r; recollect with conversion/jeveration_bridge.py collect" % (label, key))
    hidden = np.asarray(d["hidden"])
    lengths = np.asarray(d["lengths"], dtype=np.int64)
    tids = np.asarray(d["token_ids"])
    width = int(np.asarray(d["width"]).reshape(-1)[0])
    if hidden.ndim != 2 or hidden.shape[1] != width:
        raise SystemExit("%s hidden shape %s does not match width %d" % (label, hidden.shape, width))
    if "prompts" not in files:
        raise SystemExit("%s npz is missing prompts" % label)
    if int(lengths.sum()) != hidden.shape[0] or len(tids) != hidden.shape[0] or len(lengths) != len(d["prompts"]):
        raise SystemExit("%s lengths/token_ids/prompts do not match hidden rows" % label)
    return hidden, lengths, tids, width, list(d["prompts"])


def _slice_prompts(data, n_prompts):
    lengths = np.asarray(data["lengths"], dtype=np.int64)[:n_prompts]
    n_rows = int(lengths.sum())
    out = {
        "hidden": np.asarray(data["hidden"])[:n_rows],
        "lengths": lengths,
        "token_ids": np.asarray(data["token_ids"])[:n_rows],
        "width": np.asarray(data["width"], dtype=np.int32),
        "prompts": np.asarray(data["prompts"])[:n_prompts],
        "byte_lengths": np.asarray(data["byte_lengths"], dtype=np.int64)[:n_prompts]
        if _has_key(data, "byte_lengths") else np.zeros(n_prompts, dtype=np.int64),
    }
    if _has_key(data, "token_starts") and _has_key(data, "token_ends"):
        out["token_starts"] = np.asarray(data["token_starts"], dtype=np.int64)[:n_rows]
        out["token_ends"] = np.asarray(data["token_ends"], dtype=np.int64)[:n_rows]
    return out


def _byte_end_pairs(src_starts, src_ends, dst_starts, dst_ends):
    """PlatoKeys cross-tokenizer pairing: match tokens sharing a non-zero UTF-8 byte end."""
    dst_by_end = {}
    for j, (s, e) in enumerate(zip(dst_starts, dst_ends)):
        s = int(s)
        e = int(e)
        if e > s and e > 0 and e not in dst_by_end:
            dst_by_end[e] = j
    src_idx = []
    dst_idx = []
    seen_end = set()
    for i, (s, e) in enumerate(zip(src_starts, src_ends)):
        s = int(s)
        e = int(e)
        if e <= s or e <= 0 or e in seen_end or e not in dst_by_end:
            continue
        seen_end.add(e)
        src_idx.append(i)
        dst_idx.append(dst_by_end[e])
    return np.asarray(src_idx, dtype=np.int64), np.asarray(dst_idx, dtype=np.int64)


def _build_datasets(teacher, target, exact_tokens):
    th = np.asarray(teacher["hidden"], dtype=np.float32)
    gh = np.asarray(target["hidden"], dtype=np.float32)
    tlen = np.asarray(teacher["lengths"], dtype=np.int64)
    glen = np.asarray(target["lengths"], dtype=np.int64)
    out_x, out_y, out_pid = [], [], []
    tail_x, tail_y, tail_pid = [], [], []
    tpos = 0
    gpos = 0
    for prompt_id in range(len(tlen)):
        nt = int(tlen[prompt_id])
        ng = int(glen[prompt_id])
        t_rows = th[tpos:tpos + nt]
        g_rows = gh[gpos:gpos + ng]
        if exact_tokens:
            if nt != ng:
                raise SystemExit("exact token alignment but prompt %d lengths differ" % prompt_id)
            out_x.append(g_rows)
            out_y.append(t_rows)
            tail_x.append(t_rows)
            tail_y.append(g_rows)
            out_pid.append(np.full(ng, prompt_id, dtype=np.int32))
            tail_pid.append(np.full(nt, prompt_id, dtype=np.int32))
        else:
            ts = teacher["token_starts"][tpos:tpos + nt]
            te = teacher["token_ends"][tpos:tpos + nt]
            gs = target["token_starts"][gpos:gpos + ng]
            ge = target["token_ends"][gpos:gpos + ng]
            # target token -> teacher token sharing the same UTF-8 byte end
            gi, tj = _byte_end_pairs(gs, ge, ts, te)
            if len(gi):
                out_x.append(g_rows[gi])
                out_y.append(t_rows[tj])
                out_pid.append(np.full(len(gi), prompt_id, dtype=np.int32))
            # teacher token -> target token sharing the same UTF-8 byte end
            ti, gj = _byte_end_pairs(ts, te, gs, ge)
            if len(ti):
                tail_x.append(t_rows[ti])
                tail_y.append(g_rows[gj])
                tail_pid.append(np.full(len(ti), prompt_id, dtype=np.int32))
        tpos += nt
        gpos += ng
    def cat(parts, dim, dtype=np.float32):
        if not parts:
            return np.zeros((0, dim), dtype=dtype)
        return np.concatenate(parts, axis=0).astype(dtype, copy=False)
    def cat_ids(parts):
        if not parts:
            return np.zeros((0,), dtype=np.int32)
        return np.concatenate(parts, axis=0).astype(np.int32, copy=False)
    return (
        cat(out_x, target["hidden"].shape[1]), cat(out_y, teacher["hidden"].shape[1]), cat_ids(out_pid),
        cat(tail_x, teacher["hidden"].shape[1]), cat(tail_y, target["hidden"].shape[1]), cat_ids(tail_pid),
    )


def _print_metrics(prefix, metrics):
    if metrics is None:
        print("%s: no tokens" % prefix, flush=True)
        return
    print("%s: tokens=%d tok_cos=%.4f ctr_cos=%.4f r2=%.4f rel_l2=%.4f norm_ratio=%.4f chan_std_corr=%s" % (
        prefix, metrics["tokens"], metrics["tok_cos"], metrics["ctr_cos"], metrics["r2"],
        metrics["rel_l2"], metrics["norm_ratio"],
        ("%.4f" % metrics["channel_std_corr"]) if math.isfinite(metrics["channel_std_corr"]) else "nan",
    ), flush=True)


def fit(args):
    import gguf
    from gguf import GGUFWriter, GGUFValueType
    from gguf.quants import dequantize, quantize

    t = np.load(args.teacher, allow_pickle=True)
    g = np.load(args.target, allow_pickle=True)
    th, tl, tids, hw, tprompts = _validate_npz(t, "teacher")
    gh, gl, gids, bw, gprompts = _validate_npz(g, "target")
    if tprompts != gprompts:
        raise SystemExit("teacher and target prompt lists differ; collect the same prompts in the same order")
    n_prompts = len(tl)
    if n_prompts == 0:
        raise SystemExit("no prompts in calibration files")

    if args.max_tokens and max(int(tl.sum()), int(gl.sum())) > args.max_tokens:
        keep = 0
        n_keep = 0
        for i in range(n_prompts):
            add = max(int(tl[i]), int(gl[i]))
            if keep + add > args.max_tokens:
                break
            keep += add
            n_keep += 1
        if n_keep == 0:
            raise SystemExit("--max-tokens is smaller than the first prompt (%d tokens)" % int(max(tl[0], gl[0])))
        t = _slice_prompts(t, n_keep)
        g = _slice_prompts(g, n_keep)
        th, tl, tids, hw, tprompts = _validate_npz(t, "teacher")
        gh, gl, gids, bw, gprompts = _validate_npz(g, "target")
        n_prompts = n_keep
        print("using first %d tokens from %d prompts" % (keep, n_prompts), flush=True)

    exact_tokens = np.array_equal(tids, gids) and np.array_equal(tl, gl)
    teacher = {
        "hidden": th, "lengths": tl, "token_ids": tids, "prompts": np.asarray(tprompts),
        "byte_lengths": np.asarray(t["byte_lengths"], dtype=np.int64) if _has_key(t, "byte_lengths") else np.zeros(n_prompts, dtype=np.int64),
    }
    target = {
        "hidden": gh, "lengths": gl, "token_ids": gids, "prompts": np.asarray(gprompts),
        "byte_lengths": np.asarray(g["byte_lengths"], dtype=np.int64) if _has_key(g, "byte_lengths") else np.zeros(n_prompts, dtype=np.int64),
    }
    if not exact_tokens:
        for name, src in (("teacher", t), ("target", g)):
            if not _has_key(src, "token_starts") or not _has_key(src, "token_ends"):
                raise SystemExit(
                    "%s token_ids differ (cross-tokenizer alignment) but %s npz has no token spans; "
                    "recollect it with the updated collect command (/tokenize with_pieces)" % (name, name)
                )
        if not _has_key(t, "byte_lengths") or not _has_key(g, "byte_lengths"):
            raise SystemExit("cross-tokenizer alignment needs byte_lengths in both npz files; recollect both")
        if not np.array_equal(teacher["byte_lengths"], target["byte_lengths"]):
            raise SystemExit("byte lengths differ between prompt lists; prompts must be identical")
        teacher["token_starts"] = np.asarray(t["token_starts"], dtype=np.int64)
        teacher["token_ends"] = np.asarray(t["token_ends"], dtype=np.int64)
        target["token_starts"] = np.asarray(g["token_starts"], dtype=np.int64)
        target["token_ends"] = np.asarray(g["token_ends"], dtype=np.int64)
        for label, src in (("teacher", teacher), ("target", target)):
            if len(src["token_starts"]) != len(src["hidden"]) or len(src["token_ends"]) != len(src["hidden"]):
                raise SystemExit("%s token span arrays do not match hidden rows" % label)
    print("fitting %d prompts (%d teacher tokens, %d target tokens), %s alignment, width %d -> %d -> %d" % (
        n_prompts, th.shape[0], gh.shape[0], "exact-token" if exact_tokens else "UTF-8 byte-end",
        hw, bw, hw), flush=True)

    out_x, out_y, out_pid, tail_x, tail_y, tail_pid = _build_datasets(teacher, target, exact_tokens)
    if out_x.shape[0] == 0 or tail_x.shape[0] == 0:
        raise SystemExit("alignment produced no token pairs")
    print("aligned pairs: out=%d tail=%d" % (out_x.shape[0], tail_x.shape[0]), flush=True)

    val_prompts = set()
    if args.val_fraction > 0.0 and n_prompts > 1:
        n_val = max(1, int(round(n_prompts * args.val_fraction)))
        n_val = min(n_val, n_prompts - 1)
        rng = np.random.RandomState(int(args.seed))
        order = rng.permutation(n_prompts)
        val_prompts = set(int(i) for i in order[:n_val])
    val_mask_out = np.isin(out_pid, list(val_prompts))
    train_mask_out = ~val_mask_out
    val_mask_tail = np.isin(tail_pid, list(val_prompts))
    train_mask_tail = ~val_mask_tail
    if val_prompts:
        print("held-out prompts: %d train, %d val" % (n_prompts - len(val_prompts), len(val_prompts)), flush=True)
    elif args.val_fraction > 0.0:
        print("warning: only one prompt; skipping held-out split", flush=True)

    def accum(xs, ys):
        m = _Moments(xs.shape[1], ys.shape[1])
        m.add(xs, ys)
        return m

    out_train_m = accum(out_x[train_mask_out], out_y[train_mask_out])
    tail_train_m = accum(tail_x[train_mask_tail], tail_y[train_mask_tail])
    out_w_tr, out_b_tr, out_info_tr, out_mu_y_tr = _fit_from_moments(out_train_m, args.method, args.ridge, args.pca_dim)
    tail_w_tr, tail_b_tr, tail_info_tr, tail_mu_y_tr = _fit_from_moments(tail_train_m, args.method, args.ridge, args.pca_dim)
    report = {
        "teacher": os.path.abspath(args.teacher),
        "target": os.path.abspath(args.target),
        "head_width": int(hw),
        "backbone_width": int(bw),
        "prompts": int(n_prompts),
        "teacher_tokens": int(th.shape[0]),
        "target_tokens": int(gh.shape[0]),
        "aligned_pairs": {"out": int(out_x.shape[0]), "tail": int(tail_x.shape[0])},
        "alignment": "exact-token" if exact_tokens else "utf8-byte-end",
        "method": args.method,
        "ridge": float(args.ridge),
        "pca_dim": int(args.pca_dim),
        "seed": int(args.seed),
        "val_fraction": float(args.val_fraction),
        "train_prompts": int(n_prompts - len(val_prompts)),
        "val_prompts": int(len(val_prompts)),
        "metrics": {},
    }
    if val_prompts:
        report["metrics"]["out_val"] = _eval_key(out_w_tr, out_b_tr, out_x[val_mask_out], out_y[val_mask_out], out_mu_y_tr)
        report["metrics"]["tail_val"] = _eval_key(tail_w_tr, tail_b_tr, tail_x[val_mask_tail], tail_y[val_mask_tail], tail_mu_y_tr)
        _print_metrics("held-out out", report["metrics"]["out_val"])
        _print_metrics("held-out tail", report["metrics"]["tail_val"])
    else:
        report["metrics"]["out_val"] = None
        report["metrics"]["tail_val"] = None

    # Final bridge uses all prompts; val metrics above are from the train-only fit.
    out_full_m = accum(out_x, out_y)
    tail_full_m = accum(tail_x, tail_y)
    out_w, out_b, out_info, out_mu_y = _fit_from_moments(out_full_m, args.method, args.ridge, args.pca_dim)
    tail_w, tail_b, tail_info, tail_mu_y = _fit_from_moments(tail_full_m, args.method, args.ridge, args.pca_dim)
    report["metrics"]["out_full"] = _eval_key(out_w, out_b, out_x, out_y, out_mu_y)
    report["metrics"]["tail_full"] = _eval_key(tail_w, tail_b, tail_x, tail_y, tail_mu_y)
    _print_metrics("full out", report["metrics"]["out_full"])
    _print_metrics("full tail", report["metrics"]["tail_full"])

    # Evaluate the held-out metrics after the Q8_0 round trip used by the GGUF export.
    def q8_weight(w):
        a = np.ascontiguousarray(w.T, dtype=np.float32)
        q = quantize(a, gguf.GGMLQuantizationType.Q8_0)
        return np.asarray(dequantize(q, gguf.GGMLQuantizationType.Q8_0), dtype=np.float64).T

    out_w_q8 = q8_weight(out_w)
    tail_w_q8 = q8_weight(tail_w)
    if val_prompts:
        report["metrics"]["out_val_q8"] = _eval_key(out_w_q8, out_b, out_x[val_mask_out], out_y[val_mask_out], out_mu_y_tr)
        report["metrics"]["tail_val_q8"] = _eval_key(tail_w_q8, tail_b, tail_x[val_mask_tail], tail_y[val_mask_tail], tail_mu_y_tr)
        _print_metrics("held-out out q8", report["metrics"]["out_val_q8"])
        _print_metrics("held-out tail q8", report["metrics"]["tail_val_q8"])
    else:
        report["metrics"]["out_val_q8"] = None
        report["metrics"]["tail_val_q8"] = None
    report["metrics"]["out_full_q8"] = _eval_key(out_w_q8, out_b, out_x, out_y, out_mu_y)
    report["metrics"]["tail_full_q8"] = _eval_key(tail_w_q8, tail_b, tail_x, tail_y, tail_mu_y)
    report["fit"] = {"out": out_info, "tail": tail_info}
    report["train_fit"] = {"out": out_info_tr, "tail": tail_info_tr}

    if args.report_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("wrote %s" % args.report_json, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = [
        ("jeveration_bridge.head_width", int(hw), GGUFValueType.UINT32),
        ("jeveration_bridge.backbone_width", int(bw), GGUFValueType.UINT32),
        ("jeveration_bridge.ridge", float(args.ridge), GGUFValueType.FLOAT32),
        ("jeveration_bridge.method", str(args.method), GGUFValueType.STRING),
        ("jeveration_bridge.pca_dim", int(args.pca_dim), GGUFValueType.UINT32),
        ("jeveration_bridge.variance_match", 1 if args.method.endswith("_norm") else 0, GGUFValueType.UINT32),
        ("jeveration_bridge.metrics_json", json.dumps(report.get("metrics", {})), GGUFValueType.STRING),
        ("jeveration_bridge.description", "PlatoKeys closed-form affine hidden-state bridge between backbones", GGUFValueType.STRING),
    ]
    w = GGUFWriter(args.out, arch="jeveration_bridge")
    for key, val, vtype in meta:
        if vtype == GGUFValueType.UINT32:
            w.add_uint32(key, int(val))
        elif vtype == GGUFValueType.FLOAT32:
            w.add_float32(key, float(val))
        else:
            w.add_string(key, str(val))

    def add(name, arr, quant):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if quant:
            q = quantize(a, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(name, a)

    # Engine expects tail.weight ne=[head, backbone] and out.weight ne=[backbone, head];
    # GGUF reverses the numpy shape, so write .T for both.  Biases carry the affine intercept
    # b = mu_y - W @ mu_x, so y = mu_y + (x - mu_x) @ W with the existing C++ bridge graph.
    add("bridge.tail.weight", tail_w.T, True)
    add("bridge.tail.bias", tail_b, False)
    add("bridge.out.weight", out_w.T, True)
    add("bridge.out.bias", out_b, False)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote %s (%.1f MiB)" % (args.out, os.path.getsize(args.out) / 1048576.0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--url", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--prompts")
    c.add_argument("--batch", type=int, default=4)
    c.add_argument("--include-chat", action="store_true")
    c.set_defaults(fn=collect)
    f = sub.add_parser("fit")
    f.add_argument("--teacher", required=True)
    f.add_argument("--target", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--method", choices=["ridge", "ridge_norm", "procrustes", "procrustes_norm", "pca", "pca_norm"], default="ridge")
    f.add_argument("--ridge", type=float, default=1e-2)
    f.add_argument("--pca-dim", type=int, default=256)
    f.add_argument("--val-fraction", type=float, default=0.0)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--max-tokens", type=int, default=0)
    f.add_argument("--report-json")
    f.set_defaults(fn=fit)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
