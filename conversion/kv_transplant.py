#!/usr/bin/env python3
"""PlatoKeys cross-model KV transplant pipeline for the memory-transplant branch.

Pairs raw KV captures made with tools/memory-transplant/mt-kv:

  capture  (C++): prefill a prompt on one model, dump per-layer K/V rows (f32) and manifest
  study          : cross-model checks on both captures of the same prefill text
  fit            : per-target-layer Ridge maps donor K (un-roped) -> target K (un-roped)
                   and donor V -> target V, exported to a GGUF adapter
  apply          : map a donor capture into target dimensions at target positions, with the
                   target layer's RoPE re-applied; writes an inject.cfg directory for mt-kv
  inject   (C++): overwrite target rows 0..N-2 with the adapted KV, decode token N-1,
                   compare logits to the normal target run and to a write-back control

Tokenizers differ, so rows are aligned over shared UTF-8 byte ends (the same rule used by
conversion/jeveration_bridge.py).  RoPE is exactly invertible because K is stored after
RoPE and V has no position: donor K is un-rotated by its stored positions and the target
layer's RoPE is applied at the target positions.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jeveration_bridge import _Moments, _fit_from_moments, _metrics, _pieces_to_spans  # noqa: E402


class _FastMoments(_Moments):
    """Same float64 accumulated statistics, with float32 BLAS matmuls for speed."""

    def add(self, x, y):
        if x.size == 0:
            return
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise SystemExit("paired hidden-state shapes do not match")
        if x.shape[1] != self.in_dim or y.shape[1] != self.out_dim:
            raise SystemExit("paired hidden-state widths do not match metadata")
        for start in range(0, x.shape[0], 1024):
            xf = np.asarray(x[start:start + 1024], dtype=np.float32)
            yf = np.asarray(y[start:start + 1024], dtype=np.float32)
            self.n += int(xf.shape[0])
            self.sx += xf.sum(axis=0, dtype=np.float64)
            self.sy += yf.sum(axis=0, dtype=np.float64)
            self.sxx += (xf.T @ xf).astype(np.float64)
            self.sxy += (xf.T @ yf).astype(np.float64)
            self.syy += (yf.T @ yf).astype(np.float64)
            self.syy_sum += float(np.einsum("ij,ij->", yf, yf, dtype=np.float64))


ROPE_TYPES = {
    "nanbeige": "norm",   # pairs (i, i + n_rot/2)
    "spark2_5": "neox",   # pairs (2i, 2i+1)
}


# ------------------------------------------------------------------ GGUF -----

def read_rope_spec(gguf_path, layer_ids):
    import gguf
    rd = gguf.GGUFReader(gguf_path)
    f = rd.fields

    def val(key, default=None):
        if key not in f:
            if default is not None:
                return default
            raise SystemExit("%s: missing GGUF key %r" % (gguf_path, key))
        return f[key].contents()

    arch = str(val("general.architecture"))
    if arch not in ROPE_TYPES:
        raise SystemExit("unsupported architecture %r (memory-transplant knows %s)"
                         % (arch, ", ".join(sorted(ROPE_TYPES))))
    rope_type = ROPE_TYPES[arch]
    block_count = int(val(arch + ".block_count"))
    n_head_kv = int(val(arch + ".attention.head_count_kv"))
    key_length = int(val(arch + ".attention.key_length"))
    value_length = int(val(arch + ".attention.value_length"))
    n_rot = int(val(arch + ".rope.dimension_count"))
    base = float(val(arch + ".rope.freq_base"))
    pattern = None
    if (arch + ".attention.sliding_window_pattern") in f:
        pattern = [bool(int(x)) for x in val(arch + ".attention.sliding_window_pattern")]
    n_rot_swa = int(val(arch + ".rope.dimension_count_swa", default=0)) if pattern else 0
    base_swa = float(val(arch + ".rope.freq_base_swa", default=0.0)) if pattern else 0.0
    num_loops = int(val(arch + ".num_loops", default=1)) if (arch + ".num_loops") in f else 1
    spec = {
        "arch": arch,
        "rope_type": rope_type,
        "block_count": block_count,
        "num_loops": max(1, num_loops),
        "n_head_kv": n_head_kv,
        "key_length": key_length,
        "value_length": value_length,
        "layers": {},
    }
    for il in layer_ids:
        il = int(il)
        phys = il % block_count
        is_swa = bool(pattern[phys]) if pattern is not None else False
        spec["layers"][str(il)] = {
            "is_swa": is_swa,
            "n_rot": n_rot_swa if (is_swa and n_rot_swa) else n_rot,
            "freq_base": base_swa if (is_swa and base_swa) else base,
            "head_dim": key_length,
            "n_head_kv": n_head_kv,
            "k_dim": n_head_kv * key_length,
            "v_dim": n_head_kv * value_length,
        }
    return spec


# -------------------------------------------------------------- captures -----

def load_capture(d):
    with open(os.path.join(d, "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    with open(os.path.join(d, "prompt.bin"), "rb") as fh:
        prompt_bytes = fh.read()
    try:
        prompt = prompt_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemExit("%s: prompt.bin is not UTF-8: %s" % (d, exc))
    tokens = man["tokens"]
    ids = [int(t["id"]) for t in tokens]
    pieces = [bytes.fromhex(t["piece_hex"]) for t in tokens]
    starts, ends = _pieces_to_spans(prompt, pieces)
    man["_dir"] = d
    man["_prompt"] = prompt
    man["_prompt_bytes"] = prompt_bytes
    man["_ids"] = ids
    man["_pieces"] = pieces
    man["_starts"] = [int(x) for x in starts]
    man["_ends"] = [int(x) for x in ends]
    return man


def load_rows(cap, layer, kind):
    rec = next(L for L in cap["layers"] if int(L["il"]) == int(layer))
    path = os.path.join(cap["_dir"], rec["k_file" if kind == "k" else "v_file"])
    n = int(cap["prompt_len"])
    dim = int(rec["k_dim" if kind == "k" else "v_dim"])
    arr = np.fromfile(path, dtype="<f4")
    if arr.size != n * dim:
        raise SystemExit("%s: %s has %d floats, expected %d" % (path, kind, arr.size, n * dim))
    return arr.reshape(n, dim)


def align_target_to_donor(target_cap, donor_cap):
    """For each target token return the donor row index used as its KV source.

    Exact shared UTF-8 byte ends win; otherwise the donor token that contains the
    target token's end byte; otherwise the closest donor token ending before it.
    Control/empty spans use the containing boundary token.
    """
    ts, te = target_cap["_starts"], target_cap["_ends"]
    ds, de = donor_cap["_starts"], donor_cap["_ends"]
    nd = len(ds)
    valid = [(j, ds[j], de[j]) for j in range(nd) if de[j] > ds[j]]
    if not valid and nd == 0:
        raise SystemExit("donor capture has no tokens")
    exact = {}
    contains = {}
    for j, s, e in valid:
        exact.setdefault(e, j)
        for off in range(s + 1, e + 1):
            contains.setdefault(off, j)
    before = {}
    last = 0
    for j, s, e in valid:
        for off in range(s, e + 1):
            before.setdefault(off, j)
        last = j

    out = []
    for s, e in zip(ts, te):
        if e <= s:
            j = contains.get(s)
            if j is None:
                j = before.get(s, last)
            out.append(j if j is not None else 0)
            continue
        j = exact.get(e)
        if j is None:
            j = contains.get(e)
        if j is None:
            for off in range(e, s, -1):
                if off in before:
                    j = before[off]
                    break
        if j is None:
            j = last
        out.append(j)
    return np.asarray(out, dtype=np.int64)


# ----------------------------------------------------------------- RoPE ------

def apply_rope_rows(x, positions, n_rot, freq_base, rope_type, head_dim, n_head_kv, sign):
    """Rotate K rows by position (sign=+1 store, -1 undo). x: [N, n_head_kv*head_dim]."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != n_head_kv * head_dim:
        raise SystemExit("rope: shape %s does not match %d x %d" % (x.shape, n_head_kv, head_dim))
    if n_rot > head_dim or n_rot % 2:
        raise SystemExit("rope: n_rot %d invalid for head_dim %d" % (n_rot, head_dim))
    out = x.copy()
    pos = np.asarray(positions, dtype=np.float64)
    inv = freq_base ** (-2.0 * np.arange(n_rot // 2, dtype=np.float64) / float(n_rot))
    ang = pos[:, None] * inv[None, :]
    c = np.cos(ang)
    s = sign * np.sin(ang)
    if rope_type == "norm":
        # ggml GGML_ROPE_TYPE_NORMAL / LLAMA_ROPE_TYPE_NORM: adjacent pairs
        i0 = 2 * np.arange(n_rot // 2)
        i1 = i0 + 1
    elif rope_type == "neox":
        # ggml GGML_ROPE_TYPE_NEOX / LLAMA_ROPE_TYPE_NEOX: first half pairs with second half
        i0 = np.arange(n_rot // 2)
        i1 = i0 + n_rot // 2
    else:
        raise SystemExit("unknown rope type %r" % rope_type)
    for h in range(n_head_kv):
        base = h * head_dim
        x0 = x[:, base + i0]
        x1 = x[:, base + i1]
        out[:, base + i0] = x0 * c - x1 * s
        out[:, base + i1] = x0 * s + x1 * c
    return out


def rope_layer(spec, il):
    lay = spec["layers"][str(il)]
    return lay["n_rot"], lay["freq_base"], spec["rope_type"], lay["head_dim"], lay["n_head_kv"]


def unrope_k(spec, il, k, positions):
    n_rot, base, rtype, hd, nh = rope_layer(spec, il)
    return apply_rope_rows(k, positions, n_rot, base, rtype, hd, nh, -1.0)


def rerope_k(spec, il, k, positions):
    n_rot, base, rtype, hd, nh = rope_layer(spec, il)
    return apply_rope_rows(k, positions, n_rot, base, rtype, hd, nh, +1.0)


# ------------------------------------------------------------- layer pair ----

def pair_layer(target_ids, target_il, donor_ids):
    """Depth-proportional pairing: target layer index -> donor KV layer id."""
    t_ids = sorted(int(x) for x in target_ids)
    d_ids = sorted(int(x) for x in donor_ids)
    t_pos = t_ids.index(int(target_il))
    di = int(math.floor((t_pos + 0.5) * len(d_ids) / len(t_ids)))
    di = max(0, min(len(d_ids) - 1, di))
    return d_ids[di]


def pair_layer_physical(target_spec, target_ids, target_il, donor_spec, donor_ids, donor_loop=-1):
    """Loop-aware pairing by physical block depth instead of logical layer position."""
    tb = max(1, int(target_spec.get("block_count", len(target_ids))))
    db = max(1, int(donor_spec.get("block_count", len(donor_ids))))
    tp = int(target_il) % tb
    dp = int(math.floor((tp + 0.5) * db / tb))
    dp = max(0, min(db - 1, dp))
    d_loops = max(1, int(donor_spec.get("num_loops", 1)))
    d_ids = sorted(int(x) for x in donor_ids)
    if d_loops > 1:
        loop = d_loops - 1 if donor_loop < 0 else min(int(donor_loop), d_loops - 1)
        want = dp + loop * db
    else:
        want = dp
    if want in d_ids:
        return want
    return min(d_ids, key=lambda x: (abs(x - want), x))


def make_pairing(target_spec, target_ids, donor_spec, donor_ids, mode="depth", donor_loop=0):
    out = {}
    for til in sorted(int(x) for x in target_ids):
        if mode == "physical":
            out[til] = pair_layer_physical(target_spec, target_ids, til, donor_spec, donor_ids, donor_loop)
        else:
            out[til] = pair_layer(target_ids, til, donor_ids)
    return out


def donor_layer_span(donor_il, donor_ids, span):
    """Donor layer ids used as features for one paired target layer."""
    ids = sorted(int(x) for x in donor_ids)
    if span <= 0:
        return [int(donor_il)]
    idx = ids.index(int(donor_il))
    return [ids[max(0, min(len(ids) - 1, idx + k))] for k in range(-span, span + 1)]


def _cos_rows(a, b):
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    return float(np.mean(np.sum(a * b, axis=1) / (na * nb + 1e-12)))


# ---------------------------------------------------------------- study ------

def cmd_study(args):
    dc = load_capture(args.donor)
    tc = load_capture(args.target)
    if dc["_prompt_bytes"] != tc["_prompt_bytes"]:
        raise SystemExit("study: donor and target captures have different prompt bytes")
    d_spec = read_rope_spec(args.donor_gguf, [L["il"] for L in dc["layers"]])
    t_spec = read_rope_spec(args.target_gguf, [L["il"] for L in tc["layers"]])
    d_ids = [int(L["il"]) for L in dc["layers"]]
    t_ids = [int(L["il"]) for L in tc["layers"]]
    align = align_target_to_donor(tc, dc)
    nt = int(tc["prompt_len"])
    tpos = np.arange(nt, dtype=np.float64)
    dpos = np.asarray(align, dtype=np.float64)

    report = {"donor": os.path.abspath(args.donor), "target": os.path.abspath(args.target),
              "target_tokens": nt, "donor_tokens": int(dc["prompt_len"]), "layers": []}
    print("%-5s %-5s  K_val_cos K_train_cos  K_r2    V_val_cos V_train_cos  V_r2    |K|d -> |K|t   |V|d -> |V|t" % (
        "t_il", "d_il"))
    kvals, vvals = [], []
    for til in t_ids:
        dil = pair_layer(t_ids, til, d_ids)
        dk = load_rows(dc, dil, "k")[align]
        dv = load_rows(dc, dil, "v")[align]
        tk = load_rows(tc, til, "k")
        tv = load_rows(tc, til, "v")
        dk_sem = unrope_k(d_spec, dil, dk, dpos)
        tk_sem = unrope_k(t_spec, til, tk, tpos)
        kdn = float(np.mean(np.linalg.norm(dk_sem, axis=1) / math.sqrt(dk_sem.shape[1])))
        ktn = float(np.mean(np.linalg.norm(tk_sem, axis=1) / math.sqrt(tk_sem.shape[1])))
        vdn = float(np.mean(np.linalg.norm(dv, axis=1) / math.sqrt(dv.shape[1])))
        vtn = float(np.mean(np.linalg.norm(tv, axis=1) / math.sqrt(tv.shape[1])))

        ncut = max(2, int(round(nt * (1.0 - args.val_fraction))))
        ncut = min(ncut, nt - 1)
        # K map in un-roped frame
        mk = _Moments(dk_sem.shape[1], tk_sem.shape[1])
        mk.add(dk_sem[:ncut], tk_sem[:ncut])
        wk, bk, info_k, muy = _fit_from_moments(mk, args.method, args.ridge, 0)
        pred_k = (dk_sem[ncut:].astype(np.float64) @ wk + bk)
        m_k = _metrics(pred_k, tk_sem[ncut:], muy)
        tk_tr = _metrics(dk_sem[:ncut].astype(np.float64) @ wk + bk, tk_sem[:ncut], muy)
        # V map
        mv = _Moments(dv.shape[1], tv.shape[1])
        mv.add(dv[:ncut], tv[:ncut])
        wv, bv, info_v, muvy = _fit_from_moments(mv, args.method, args.ridge, 0)
        pred_v = (dv[ncut:].astype(np.float64) @ wv + bv)
        m_v = _metrics(pred_v, tv[ncut:], muvy)
        tv_tr = _metrics(dv[:ncut].astype(np.float64) @ wv + bv, tv[:ncut], muvy)

        kvals.append(m_k["tok_cos"]); vvals.append(m_v["tok_cos"])
        report["layers"].append({
            "target_il": int(til), "donor_il": int(dil),
            "donor_k_rms": kdn, "target_k_rms": ktn,
            "donor_v_rms": vdn, "target_v_rms": vtn,
            "ridge_k_val": m_k, "ridge_k_train": tk_tr,
            "ridge_v_val": m_v, "ridge_v_train": tv_tr,
        })
        print("%-5d %-5d  %9.4f %11.4f %6.4f  %9.4f %11.4f %6.4f   %6.3f -> %6.3f   %6.3f -> %6.3f" % (
            til, dil, m_k["tok_cos"], tk_tr["tok_cos"], m_k["r2"],
            m_v["tok_cos"], tv_tr["tok_cos"], m_v["r2"], kdn, ktn, vdn, vtn))
    report["mean"] = {"k_val_cos": float(np.mean(kvals)), "v_val_cos": float(np.mean(vvals))}
    print("mean: K_val_cos=%.4f V_val_cos=%.4f" % (report["mean"]["k_val_cos"], report["mean"]["v_val_cos"]))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print("wrote", args.out)


# ------------------------------------------------------------------ fit ------

def _adapter_reader(path):
    import gguf
    rd = gguf.GGUFReader(path)
    meta = {}
    for k in ("kv_transplant.version", "kv_transplant.donor_arch", "kv_transplant.target_arch",
              "kv_transplant.method", "kv_transplant.ridge", "kv_transplant.pairing_json",
              "kv_transplant.metrics_json", "kv_transplant.dims_json"):
        if k not in rd.fields:
            raise SystemExit("adapter %s missing %s" % (path, k))
        v = rd.fields[k].contents()
        meta[k.split(".", 1)[1]] = v.item() if hasattr(v, "item") else v
    if "kv_transplant.donor_span" in rd.fields:
        meta["donor_span"] = int(rd.fields["kv_transplant.donor_span"].contents())
    else:
        meta["donor_span"] = 0
    dims = json.loads(str(meta["dims_json"]))
    tensors = {t.name: np.asarray(t.data, dtype=np.float32) for t in rd.tensors}
    layers = {}
    for key, d in dims.items():
        t = int(key)
        entry = {}
        for kind in ("k", "v"):
            in_dim, out_dim = int(d[kind + "_in"]), int(d[kind + "_out"])
            wname = "blk.%d.%s.weight" % (t, kind)
            bname = "blk.%d.%s.bias" % (t, kind)
            arr = tensors[wname]
            if arr.shape == (out_dim, in_dim):
                w = arr.T
            elif arr.shape == (in_dim, out_dim):
                w = arr
            else:
                raise SystemExit("adapter tensor %s shape %s cannot be %dx%d" % (wname, arr.shape, in_dim, out_dim))
            b = tensors[bname].reshape(out_dim)
            entry[kind + "_in"] = in_dim
            entry[kind + "_out"] = out_dim
            entry[kind + "_w"] = np.array(w, dtype=np.float32, copy=True)
            entry[kind + "_b"] = np.array(b, dtype=np.float32, copy=True)
        if "blk.%d.bos_k" % t in tensors:
            entry["bos_k"] = np.array(tensors["blk.%d.bos_k" % t], dtype=np.float32, copy=True).reshape(-1)
            entry["bos_v"] = np.array(tensors["blk.%d.bos_v" % t], dtype=np.float32, copy=True).reshape(-1)
        layers[t] = entry
    return {"meta": meta, "dims": dims, "pairing": json.loads(str(meta["pairing_json"])),
            "metrics": json.loads(str(meta["metrics_json"])), "layers": layers}


def cmd_fit(args):
    import gguf
    from gguf import GGUFWriter, GGUFValueType

    if len(args.donor_captures) != len(args.target_captures):
        raise SystemExit("fit: give one --target-captures entry per --donor-captures entry")
    pairs = []
    for dd, td in zip(args.donor_captures, args.target_captures):
        dc = load_capture(dd)
        tc = load_capture(td)
        if dc["_prompt_bytes"] != tc["_prompt_bytes"]:
            raise SystemExit("fit: captures %s and %s have different prompt bytes" % (dd, td))
        pairs.append((dc, tc))
    donor_ils = [int(L["il"]) for L in pairs[0][0]["layers"]]
    target_ils = [int(L["il"]) for L in pairs[0][1]["layers"]]
    d_spec = read_rope_spec(args.donor_gguf, donor_ils)
    t_spec = read_rope_spec(args.target_gguf, target_ils)
    if getattr(args, "pairing_json", None):
        pj = json.load(open(args.pairing_json, encoding="utf-8"))
        raw_pair = pj.get("pairing", pj)
        pairing = {int(t): int(raw_pair[str(t)]) for t in target_ils}
        for t, d in pairing.items():
            if d not in donor_ils:
                raise SystemExit("fit: pairing for target layer %d names missing donor layer %d" % (t, d))
    else:
        pairing = make_pairing(t_spec, target_ils, d_spec, donor_ils, args.pair_mode, args.donor_loop)

    donor_span = int(getattr(args, "donor_span", 0))
    if donor_span > 0 and getattr(args, "donor_features", "native") != "concat":
        raise SystemExit("fit: --donor-span needs --donor-features concat")

    n_prompts = len(pairs)
    if n_prompts >= 2 and args.val_fraction > 0:
        rng = np.random.RandomState(int(args.seed))
        n_val = max(1, int(round(n_prompts * args.val_fraction)))
        n_val = min(n_val, n_prompts - 1)
        val_pids = set(int(i) for i in rng.permutation(n_prompts)[:n_val])
    else:
        val_pids = set()

    adapters = {}
    report = {
        "donor_arch": d_spec["arch"], "target_arch": t_spec["arch"],
        "donor_layers": len(donor_ils), "target_layers": len(target_ils),
        "prompts": n_prompts, "method": args.method, "ridge": float(args.ridge),
        "donor_features": getattr(args, "donor_features", "native"),
        "donor_span": donor_span,
        "pair_mode": ("json" if getattr(args, "pairing_json", None) else args.pair_mode),
        "donor_loop": int(args.donor_loop),
        "val_prompts": len(val_pids), "layers": [],
    }
    print("%-5s %-5s %11s %11s %10s %10s %10s %10s" % (
        "t_il", "d_il", "K_val_cos", "K_train_cos", "K_r2", "V_val_cos", "V_train_cos", "V_r2"))
    for til in target_ils:
        dil = pairing[til]
        use_donor = donor_layer_span(dil, donor_ils, donor_span)
        chunks = []
        for pi, (dc, tc) in enumerate(pairs):
            align = align_target_to_donor(tc, dc)
            nt = int(tc["prompt_len"])
            tpos = np.arange(nt, dtype=np.float64)
            dpos = np.asarray(align, dtype=np.float64)
            feats = []
            for dl in use_donor:
                dk = unrope_k(d_spec, dl, load_rows(dc, dl, "k")[align], dpos)
                dv = load_rows(dc, dl, "v")[align]
                feats.append((dk, dv))
            tk = unrope_k(t_spec, til, load_rows(tc, til, "k"), tpos)
            tv = load_rows(tc, til, "v")
            chunks.append({"pid": pi, "nt": nt, "feat": feats, "tk": tk, "tv": tv})

        def donor_feature(ch, src_key):
            if getattr(args, "donor_features", "native") == "concat":
                parts = []
                for dk_sem, dv in ch["feat"]:
                    parts.extend((dk_sem, dv))
                return np.concatenate(parts, axis=1)
            return ch["feat"][0][0 if src_key == "dk" else 1]

        def split_rows(dst_key):
            xtr, ytr, xva, yva = [], [], [], []
            for ch in chunks:
                nt = ch["nt"]
                x = donor_feature(ch, "dk")
                y = ch[dst_key]
                if val_pids:
                    if ch["pid"] in val_pids:
                        xva.append(x)
                        yva.append(y)
                    else:
                        xtr.append(x)
                        ytr.append(y)
                elif args.val_fraction > 0:
                    ncut = int(round(nt * (1.0 - args.val_fraction)))
                    ncut = max(1, min(nt - 1, ncut))
                    xtr.append(x[:ncut])
                    ytr.append(y[:ncut])
                    xva.append(x[ncut:])
                    yva.append(y[ncut:])
                else:
                    xtr.append(x)
                    ytr.append(y)
            def cat(parts):
                return np.concatenate(parts, axis=0) if parts else np.zeros((0, 0))
            return cat(xtr), cat(ytr), cat(xva), cat(yva)

        def fit_one(kind, src_key, dst_key):
            xtr, ytr, xva, yva = split_rows(dst_key)
            if xtr.shape[0] == 0:
                raise SystemExit("fit: no training rows for target layer %d (%s); check val_fraction" % (til, kind))
            m = _FastMoments(xtr.shape[1], ytr.shape[1])
            m.add(xtr, ytr)
            wtr, btr, _, mutr = _fit_from_moments(m, args.method, args.ridge, 0)
            train_metrics = _metrics(xtr.astype(np.float64) @ wtr + btr, ytr, mutr)
            if xva.shape[0] > 0:
                val_metrics = _metrics(xva.astype(np.float64) @ wtr + btr, yva, mutr)
            else:
                val_metrics = None
            if xva.shape[0] > 0:
                mv = _FastMoments(xva.shape[1], yva.shape[1])
                mv.add(xva, yva)
                m.n += mv.n
                m.sx += mv.sx
                m.sy += mv.sy
                m.sxx += mv.sxx
                m.sxy += mv.sxy
                m.syy += mv.syy
                m.syy_sum += mv.syy_sum
            w, b, _, _ = _fit_from_moments(m, args.method, args.ridge, 0)
            return w, b, val_metrics, train_metrics

        def fit_both():
            xtr, tktr, xva, tkva = split_rows("tk")
            _, tvtr, _, tvva = split_rows("tv")
            if xtr.shape[0] == 0:
                raise SystemExit("fit: no training rows for target layer %d; check val_fraction" % til)
            kout = tktr.shape[1]
            yout = kout + tvtr.shape[1]
            ytr = np.concatenate([tktr, tvtr], axis=1)
            ntr = xtr.shape[0]
            if xva.shape[0] > 0:
                xall = np.concatenate([xtr, xva], axis=0)
                yall = np.concatenate([ytr, np.concatenate([tkva, tvva], axis=1)], axis=0)
            else:
                xall, yall = xtr, ytr
            m = _FastMoments(xall.shape[1], yout)
            m.add(xall, yall)
            w, b, _, mu = _fit_from_moments(m, args.method, args.ridge, 0)
            ptr = xtr.astype(np.float64) @ w + b
            k_tr = _metrics(ptr[:, :kout], tktr, mu[:kout])
            v_tr = _metrics(ptr[:, kout:], tvtr, mu[kout:])
            if xva.shape[0] > 0:
                pva = xva.astype(np.float64) @ w + b
                k_va = _metrics(pva[:, :kout], tkva, mu[:kout])
                v_va = _metrics(pva[:, kout:], tvva, mu[kout:])
            else:
                k_va = v_va = None
            return w[:, :kout], b[:kout], w[:, kout:], b[kout:], k_va, k_tr, v_va, v_tr

        if getattr(args, "donor_features", "native") == "concat":
            wk, bk, wv, bv, mkv, mkt, mvv, mvt = fit_both()
        else:
            wk, bk, mkv, mkt = fit_one("k", "dk", "tk")
            wv, bv, mvv, mvt = fit_one("v", "dv", "tv")
        bos_ks, bos_vs = [], []
        for ch in chunks:
            # Prompt-independent target rows (e.g. the empty BOS token): their KV
            # cannot come from the donor and are stored as per-layer constants.
            empty = np.array([(tc["_ends"][i] <= tc["_starts"][i]) for i in range(ch["nt"])])
            if empty.any():
                bos_ks.append(ch["tk"][empty])
                bos_vs.append(ch["tv"][empty])
        adapters[til] = {
            "k_in": int(wk.shape[0]), "k_out": int(wk.shape[1]),
            "v_in": int(wv.shape[0]), "v_out": int(wv.shape[1]),
            "k_w": wk.astype(np.float32), "k_b": bk.astype(np.float32),
            "v_w": wv.astype(np.float32), "v_b": bv.astype(np.float32),
        }
        if bos_ks:
            adapters[til]["bos_k"] = np.concatenate(bos_ks, axis=0).mean(axis=0).astype(np.float32)
            adapters[til]["bos_v"] = np.concatenate(bos_vs, axis=0).mean(axis=0).astype(np.float32)
        kvc = mkv["tok_cos"] if mkv else float("nan")
        vvc = mvv["tok_cos"] if mvv else float("nan")
        kr2 = (mkv or mkt)["r2"]
        vr2 = (mvv or mvt)["r2"]
        print("%-5d %-5d %11.4f %11.4f %10.4f %10.4f %10.4f %10.4f" % (
            til, dil, kvc, mkt["tok_cos"], kr2, vvc, mvt["tok_cos"], vr2))
        report["layers"].append({
            "target_il": int(til), "donor_il": int(dil),
            "k_val": mkv, "k_train": mkt, "v_val": mvv, "v_train": mvt,
        })
        report.setdefault("summary", {"k_val_cos": [], "v_val_cos": []})
        if mkv:
            report["summary"]["k_val_cos"].append(kvc)
        if mvv:
            report["summary"]["v_val_cos"].append(vvc)
    pairing = {str(til): int(pairing[til]) for til in target_ils}
    dims = {str(t): {(k + "_" + sfx): adapters[t][k + "_" + sfx] for k in ("k", "v")
                     for sfx in ("in", "out")} for t in target_ils}
    for t in target_ils:
        dims[str(t)]["donor_layers"] = donor_layer_span(pairing[str(t)], donor_ils, donor_span)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    writer = GGUFWriter(args.out, arch="kv_transplant")
    writer.add_uint32("kv_transplant.version", 1)
    writer.add_string("kv_transplant.donor_arch", d_spec["arch"])
    writer.add_string("kv_transplant.target_arch", t_spec["arch"])
    writer.add_string("kv_transplant.method", args.method)
    writer.add_float32("kv_transplant.ridge", float(args.ridge))
    writer.add_uint32("kv_transplant.donor_span", donor_span)
    writer.add_string("kv_transplant.pairing_json", json.dumps(pairing))
    writer.add_string("kv_transplant.dims_json", json.dumps(dims))
    writer.add_string("kv_transplant.metrics_json", json.dumps(report))
    writer.add_string("kv_transplant.description",
                      "PlatoKeys per-layer affine KV adapter (K un-roped, V direct)")
    for til in target_ils:
        a = adapters[til]
        for kind in ("k", "v"):
            w = a[kind + "_w"]
            b = a[kind + "_b"]
            writer.add_tensor("blk.%d.%s.weight" % (til, kind), np.ascontiguousarray(w.T, dtype=np.float32))
            writer.add_tensor("blk.%d.%s.bias" % (til, kind), np.ascontiguousarray(b, dtype=np.float32))
        if "bos_k" in a:
            writer.add_tensor("blk.%d.bos_k" % til, np.ascontiguousarray(a["bos_k"], dtype=np.float32))
            writer.add_tensor("blk.%d.bos_v" % til, np.ascontiguousarray(a["bos_v"], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # verify the exported adapter is readable and numerically identical to the fit
    back = _adapter_reader(args.out)
    for til in target_ils:
        a = adapters[til]
        b = back["layers"][til]
        for kind in ("k", "v"):
            if a[kind + "_w"].shape != b[kind + "_w"].shape:
                raise SystemExit("adapter roundtrip shape mismatch on layer %d %s" % (til, kind))
            err = float(np.max(np.abs(a[kind + "_w"] - b[kind + "_w"])))
            berr = float(np.max(np.abs(a[kind + "_b"] - b[kind + "_b"])))
            if err > 1e-5 or berr > 1e-6:
                raise SystemExit("adapter roundtrip mismatch on layer %d %s: %.3g" % (til, kind, err))
        if "bos_k" in a:
            for kind in ("bos_k", "bos_v"):
                if not np.allclose(a[kind], b[kind], atol=1e-6, rtol=0):
                    raise SystemExit("adapter roundtrip mismatch on layer %d %s" % (til, kind))
    report["adapter"] = os.path.abspath(args.out)
    report["adapter_bytes"] = int(os.path.getsize(args.out))
    if args.report_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print("wrote", args.report_json)
    print("wrote %s (%.1f MiB), roundtrip verified" % (args.out, os.path.getsize(args.out) / 1048576.0))


# ------------------------------------------------------------------ apply ----

def cmd_apply(args):
    ad = _adapter_reader(args.adapter)
    dc = load_capture(args.donor_capture)
    tc = load_capture(args.target_capture)
    if dc["_prompt_bytes"] != tc["_prompt_bytes"]:
        raise SystemExit("apply: donor and target captures have different prompt bytes")
    donor_ils = [int(L["il"]) for L in dc["layers"]]
    target_ils = [int(L["il"]) for L in tc["layers"]]
    if sorted(int(k) for k in ad["pairing"]) != sorted(target_ils):
        raise SystemExit("apply: adapter target layers do not match target capture")
    d_spec = read_rope_spec(args.donor_gguf, donor_ils)
    t_spec = read_rope_spec(args.target_gguf, target_ils)

    align = align_target_to_donor(tc, dc)
    nt = int(tc["prompt_len"])
    tpos = np.arange(nt, dtype=np.float64)
    dpos = np.asarray(align, dtype=np.float64)
    os.makedirs(args.out, exist_ok=True)
    cfg_lines = ["tokens %d %s" % (nt, " ".join(str(t) for t in tc["_ids"]))]
    dims_out = {}
    donor_span = int(ad["meta"].get("donor_span", 0))
    for til in target_ils:
        dil = int(ad["pairing"][str(til)])
        a = ad["layers"][til]
        use_donor = donor_layer_span(dil, donor_ils, donor_span)
        if getattr(args, "donor_features", "native") == "concat":
            parts = []
            for dl in use_donor:
                dk_sem = unrope_k(d_spec, dl, load_rows(dc, dl, "k")[align], dpos)
                dv = load_rows(dc, dl, "v")[align]
                parts.extend((dk_sem, dv))
            xfeat = np.concatenate(parts, axis=1).astype(np.float64)
            if xfeat.shape[1] != a["k_in"] or xfeat.shape[1] != a["v_in"]:
                raise SystemExit("apply: donor layer %d feature dim does not match adapter" % dil)
            k_sem = xfeat @ a["k_w"].astype(np.float64) + a["k_b"].astype(np.float64)
            v = (xfeat @ a["v_w"].astype(np.float64) + a["v_b"].astype(np.float64)).astype(np.float32)
        else:
            if donor_span > 0:
                raise SystemExit("apply: adapter needs --donor-features concat for donor_span=%d" % donor_span)
            dk_sem = unrope_k(d_spec, dil, load_rows(dc, dil, "k")[align], dpos)
            dv = load_rows(dc, dil, "v")[align]
            if dk_sem.shape[1] != a["k_in"] or dv.shape[1] != a["v_in"]:
                raise SystemExit("apply: donor layer %d dims do not match adapter" % dil)
            k_sem = dk_sem.astype(np.float64) @ a["k_w"].astype(np.float64) + a["k_b"].astype(np.float64)
            v = (dv.astype(np.float64) @ a["v_w"].astype(np.float64) + a["v_b"].astype(np.float64)).astype(np.float32)
        if "bos_k" in a:
            empty = np.array([(tc["_ends"][i] <= tc["_starts"][i]) for i in range(nt)])
            if empty.any():
                k_sem = np.asarray(k_sem, dtype=np.float64).copy()
                v = np.asarray(v, dtype=np.float32).copy()
                k_sem[empty] = a["bos_k"].astype(np.float64)
                v[empty] = a["bos_v"].astype(np.float32)
        k = rerope_k(t_spec, til, k_sem, tpos).astype(np.float32)
        t_rec = next(L for L in tc["layers"] if int(L["il"]) == til)
        if k.shape[1] != int(t_rec["k_dim"]) or v.shape[1] != int(t_rec["v_dim"]):
            raise SystemExit("apply: mapped dims do not match target layer %d" % til)
        kfile = "k_l%03d.bin" % til
        vfile = "v_l%03d.bin" % til
        k.astype("<f4").tofile(os.path.join(args.out, kfile))
        v.astype("<f4").tofile(os.path.join(args.out, vfile))
        dims_out[str(til)] = {"k_dim": int(k.shape[1]), "v_dim": int(v.shape[1]),
                              "donor_layer": dil, "is_swa": bool(t_spec["layers"][str(til)]["is_swa"])}
        cfg_lines.append("layer %d %s %s %d %d" % (til, kfile, vfile, k.shape[1], v.shape[1]))
    cfg_lines.append("end")
    with open(os.path.join(args.out, "inject.cfg"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(cfg_lines) + "\n")
    meta = {
        "adapter": os.path.abspath(args.adapter),
        "donor_capture": os.path.abspath(args.donor_capture),
        "target_capture": os.path.abspath(args.target_capture),
        "donor_tokens": int(dc["prompt_len"]), "target_tokens": nt,
        "aligned_positions": nt,
        "prompt_sha256": args.prompt_sha256 if hasattr(args, "prompt_sha256") else None,
        "layers": dims_out,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print("apply ok: %d target tokens, %d layers -> %s" % (nt, len(target_ils), args.out))


# ------------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("study", help="PlatoKeys cross-model KV study on two captures of the same prompt")
    s.add_argument("--donor", required=True)
    s.add_argument("--target", required=True)
    s.add_argument("--donor-gguf", required=True)
    s.add_argument("--target-gguf", required=True)
    s.add_argument("--method", choices=["ridge", "ridge_norm", "procrustes", "procrustes_norm"],
                   default="ridge")
    s.add_argument("--ridge", type=float, default=1e-2)
    s.add_argument("--val-fraction", type=float, default=0.2)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_study)

    f = sub.add_parser("fit", help="fit the per-layer KV adapter and export a GGUF")
    f.add_argument("--donor-gguf", required=True)
    f.add_argument("--target-gguf", required=True)
    f.add_argument("--donor-captures", nargs="+", required=True)
    f.add_argument("--target-captures", nargs="+", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--report-json")
    f.add_argument("--method", choices=["ridge", "ridge_norm", "procrustes", "procrustes_norm"],
                   default="ridge")
    f.add_argument("--ridge", type=float, default=1e-2)
    f.add_argument("--val-fraction", type=float, default=0.1)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--donor-features", choices=["native", "concat"], default="native",
                   help="donor KV features per layer: native (K->K, V->V) or concat (un-roped K + V for both)")
    f.add_argument("--donor-span", type=int, default=0,
                   help="with concat, also include this many neighbouring donor layers on each side")
    f.add_argument("--pair-mode", choices=["depth", "physical"], default="depth")
    f.add_argument("--pairing-json", help="explicit target->donor layer pairing JSON (overrides --pair-mode)")
    f.add_argument("--donor-loop", type=int, default=0,
                   help="donor loop index for --pair-mode physical when donor has loops (-1 = last)")
    f.set_defaults(fn=cmd_fit)

    a = sub.add_parser("apply", help="map a donor capture to target-ready KV rows for mt-kv inject")
    a.add_argument("--adapter", required=True)
    a.add_argument("--donor-capture", required=True)
    a.add_argument("--target-capture", required=True)
    a.add_argument("--donor-gguf", required=True)
    a.add_argument("--target-gguf", required=True)
    a.add_argument("--donor-features", choices=["native", "concat"], default="native",
                   help="must match the feature mode used when fitting the adapter")
    a.add_argument("--out", required=True)
    a.set_defaults(fn=cmd_apply)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
