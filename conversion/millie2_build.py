#!/usr/bin/env python3
"""Chunked, resumable build of the fork GGUF (the harness kills >60 s background
jobs, so the 36 GB conversion has to run in foreground slices).

    python3 conversion/millie2_build.py dump [seconds]
    python3 conversion/millie2_build.py assemble
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import millie2_container as M
import gguf
from gguf.constants import GGMLQuantizationType as QT

BIN = os.path.join(M.SRC_DIR, "tensors.bin")
IDX = os.path.join(M.SRC_DIR, "tensors.json")
OUT = os.path.join(M.SRC_DIR, "Millie-2-Ternary-fork.gguf")


def load_idx():
    if os.path.exists(IDX):
        with open(IDX) as f:
            return json.load(f)
    return {}


def steps():
    """Yield (out_name, src_name, ne, kind, slice_or_None) in file order."""
    for suffix, target in M.TOP_MAP.items():
        sname = M.PRE + suffix
        if sname not in M.TENSORS:
            sname = suffix
        if sname not in M.TENSORS:
            continue
        e = M.TENSORS[sname]
        yield target, sname, M.logical_ne(e["logical_shape"]), e["kind"], None

    for il in range(48):
        for suffix, (target, _) in M.LAYER_MAP.items():
            sname = f"{M.PRE}layers.{il}.{suffix}"
            if sname not in M.TENSORS:
                continue
            e = M.TENSORS[sname]
            ne = M.logical_ne(e["logical_shape"])
            if target == "ssm_conv1d.weight":
                ne = (e["logical_shape"][-1], e["logical_shape"][0])
            elif target == "ffn_gate_inp_shexp.weight":
                ne = (max(e["logical_shape"]),)
            kind = e["kind"]
            if target == "ffn_gate_inp.weight" and f"{M.PRE}layers.{il}.mlp.skip_router_lora_A.weight" in M.TENSORS:
                kind = "router_merged"
            if target == "ffn_gate_up_exps.weight":
                half = (ne[0], ne[1] // 2, ne[2])
                for tgt, k in (("ffn_gate_exps.weight", "ternary_gate"), ("ffn_up_exps.weight", "ternary_up")):
                    yield f"blk.{il}.{tgt}", sname, half, k, None
                continue
            yield f"blk.{il}.{target}", sname, ne, kind, None

        if il == 1:
            for suffix, (target, ne) in {
                "ple.key_proj.weight":    ("ple_key.weight",        None),
                "ple.value_proj.weight":  ("ple_value.weight",      None),
                "ple.norm_key.weight":    ("ple_norm_key.weight",   (10240,)),
                "ple.norm_query.weight":  ("ple_norm_query.weight", (10240,)),
                "ple.norm_conv.weight":   ("ple_norm_conv.weight",  (10240,)),
                "ple.conv1d.weight":      ("ple_conv1d.weight",     (4, 10240)),
            }.items():
                sname = f"{M.PRE}layers.{il}.{suffix}"
                if sname in M.TENSORS:
                    e = M.TENSORS[sname]
                    n_e = ne if ne is not None else M.logical_ne(e["logical_shape"])
                    yield f"blk.{il}.{target}", sname, n_e, e["kind"], None

        sname = f"{M.PRE}layers.{il}.self_attn.indexer.index_qk_proj.weight"
        if sname in M.TENSORS:
            e = M.TENSORS[sname]
            q, n_in = int(e["logical_shape"][0]), int(e["logical_shape"][1])
            yield f"blk.{il}.indexer.q_proj.weight", sname, (n_in, 512), "raw", (0, 512)
            yield f"blk.{il}.indexer.k_proj.weight", sname, (n_in, q - 512), "raw", (512, q)



Q4_GD = np.dtype([("d", "<f2"), ("sc", "i1"), ("qs", "u1", (8,))])
PERM48 = np.arange(48).reshape(16, 3).transpose(1, 0).reshape(48)
PERM48_1 = PERM48


def q4_groups(raw):
    src = np.frombuffer(np.ascontiguousarray(raw), dtype=np.dtype(
        [("d", "<f2"), ("sc", "i1", (32,)), ("qs", "u1", (256,))]))
    g = np.empty(len(src) * 32, dtype=Q4_GD)
    g["d"] = np.repeat(src["d"], 32)
    g["sc"] = src["sc"].reshape(-1)
    g["qs"] = src["qs"].reshape(-1, 8)
    return g


def q4_pack(g):
    n = len(g) // 4
    g = g[: n * 4].reshape(n, 4)
    out = np.empty(n, dtype=np.dtype([("d", "<f2", (4,)), ("sc", "i1", (4,)), ("qs", "u1", (32,))]))
    out["d"] = g["d"]
    out["sc"] = g["sc"]
    out["qs"] = g["qs"].reshape(n, 32)
    return out.view(np.uint8)


def perm_rows_groups(g, nrows, gpr, row_offset, rows_per_head, perm):
    mat = g.reshape(nrows, gpr)
    heads = mat[row_offset:].reshape(48, rows_per_head, gpr)
    mat[row_offset:] = heads[perm].reshape(-1, gpr)
    return mat.reshape(-1)


def perm_cols_groups(g, nrows, gpr, perm):
    mat = g.reshape(nrows, gpr)
    v = mat.reshape(nrows, 48, gpr // 48)
    mat = v[:, perm, :].reshape(nrows, gpr)
    return mat.reshape(-1)

def encode(src, sname, ne, kind, sl):
    if kind == "router_merged":
        # The release routing contract says the skip-router LoRA only feeds the
        # admission decision (gate(previous residual) + B(A(...))); the actual
        # expert selection uses the ORIGINAL gate on the local expert input.
        # llama.cpp has no admission stage, so the gate must stay untouched --
        # merging the LoRA corrupts every routing decision and the model emits
        # digit spam. Copy the gate verbatim instead of merging.
        base = np.array(src.array(sname), copy=True).view("<u2")
        w = (base.astype(np.uint32) << 16).view(np.float32).reshape(512, 2560)
        return np.ascontiguousarray(w.T).view(np.uint8).reshape(-1), int(QT.F32)
    e = M.TENSORS[sname]
    n_el = int(np.prod(ne))
    if kind in ("ternary_gate", "ternary_up"):
        total = n_el * 2
        raw = M.reorder_ternary(src.array(sname), total)
        blocks = np.frombuffer(raw, np.uint8).reshape(512, total // (512 * 128), 28)
        half = blocks.shape[1] // 2
        part = blocks[:, :half] if kind == "ternary_gate" else blocks[:, half:]
        return np.ascontiguousarray(part).view(np.uint8).reshape(-1), int(QT.TQ_MILLIE2G)
    if kind == "ternary":
        raw = M.reorder_ternary(src.array(sname), n_el)
        assert len(raw) == n_el // M.NEW_TERN_BLOCK * M.NEW_TERN_BYTES, (sname, len(raw), n_el)
        return raw, int(QT.TQ_MILLIE2G)
    if kind == "q4":
        raw = src.array(sname)
        nrows = n_el // ne[0]
        gpr = ne[0] // 16
        g = q4_groups(raw)
        # V heads must be tiled for ggml broadcast (see _LinearAttentionVReorderBase
        # in the fork's converter): grouped [k0 v0..v2, k1 v0..v2, ...] -> tiled
        # [v0 k0..k15, v1 k0..k15, v2 k0..k15]
        if "linear_attn.in_proj_qkv" in sname:
            g = perm_rows_groups(g, nrows, gpr, nrows - 48 * 128, 128, PERM48)
        elif "linear_attn.in_proj_z" in sname:
            g = perm_rows_groups(g, nrows, gpr, 0, 128, PERM48)
        elif "linear_attn.in_proj_a" in sname or "linear_attn.in_proj_b" in sname:
            g = perm_rows_groups(g, nrows, gpr, 0, 1, PERM48)
        elif "linear_attn.out_proj" in sname:
            g = perm_cols_groups(g, nrows, gpr, PERM48)
        raw = q4_pack(g)
        assert len(raw) == n_el // M.NEW_Q4_BLOCK * M.NEW_Q4_BYTES, (sname, len(raw), n_el)
        return raw, int(QT.Q4_MILLIE2G)
    raw = src.array(sname)
    nb = len(raw)
    if sl is not None:
        a, b = sl
        per = nb // (b - a + 0) if False else None
    if sl is not None:
        # split the fused [rows, n_in] bf16 tensor on output rows
        rows_total = M.TENSORS[sname]["logical_shape"][0]
        per_row = nb // rows_total
        a, b = sl
        raw = raw[a * per_row: b * per_row]
    n_el = int(np.prod(ne))
    if "linear_attn.conv1d" in sname:
        f = np.array(np.ascontiguousarray(raw).view("<f4" if len(raw) == n_el * 4 else "<f2"), copy=True)
        mat = f.reshape(10240, -1)
        v = mat[4096:].reshape(48, 128, -1)
        mat[4096:] = v[PERM48].reshape(-1, mat.shape[1])
        raw = np.ascontiguousarray(mat).view(np.uint8).reshape(-1)
    elif "linear_attn.A_log" in sname or "linear_attn.dt_bias" in sname:
        f = np.array(np.ascontiguousarray(raw).view("<f2"), copy=True)
        raw = f[PERM48_1].view(np.uint8)
    if raw.dtype != np.uint8:
        raw = raw.view(np.uint8)
    if len(raw) == n_el * 2:
        # bf16 -> f32: the graph mixes these with f32 activations in binary ops
        u = np.ascontiguousarray(raw).view("<u2")
        raw = ((u.astype(np.uint32) << 16).view(np.float32)).view(np.uint8)
        dt = int(QT.F32)
    elif len(raw) == n_el * 4:
        dt = int(QT.F32)
    elif len(raw) == n_el:
        dt = int(QT.I8)
    else:
        raise ValueError(f"raw size mismatch {sname}: {len(raw)} vs {n_el}")
    if raw.dtype != np.uint8:
        raw = raw.view(np.uint8)
    if sname.endswith("A_log") or sname.endswith("dt_bias"):
        f = np.array(raw.view("<f4"), copy=True).reshape(-1, 1)
        f = f.reshape(48, 1)[PERM48].reshape(-1)
        if sname.endswith("A_log"):
            f = -np.exp(f)
        raw = f.view(np.uint8)
    elif sname.endswith("conv1d"):
        f = np.array(raw.view("<f4"), copy=True).reshape(ne[1], ne[0], -1)
        ch = f.reshape(ne[1], ne[0])
        ch = ch.reshape(80, 128, ne[0])
        ch[16:] = ch[16:][PERM48]
        raw = ch.reshape(-1).view(np.uint8)
    elif (sname.endswith("norm.weight") and not sname.endswith("linear_attn.norm.weight")) or \
            sname.endswith(("ple.norm_key.weight", "ple.norm_query.weight", "ple.norm_conv.weight")):
        f = np.array(raw.view("<f4"), copy=True)
        raw = (f + 1.0).view(np.uint8)
    return raw, dt


def dump(budget):
    idx = load_idx()
    src = M.Source(M.SRC)
    t0 = time.time()
    added = 0
    with open(BIN, "ab") as fb:
        for out_name, sname, ne, kind, sl in steps():
            if out_name in idx and kind != "router_merged":
                continue
            if time.time() - t0 > budget:
                break
            raw, dt = encode(src, sname, ne, kind, sl)
            off = fb.tell()
            fb.write(raw)
            pad = (-len(raw)) % 32
            if pad:
                fb.write(b"\0" * pad)
            idx[out_name] = {"src": sname, "shape": list(ne), "dtype": dt,
                             "offset": off, "nbytes": len(raw)}
            added += 1
    with open(IDX, "w") as f:
        json.dump(idx, f)
    total = sum(1 for _ in steps())
    print(f"dumped {added} tensors, {len(idx)}/{total} done, bin={os.path.getsize(BIN)}")
    return 0


def assemble():
    idx = load_idx()
    total = sum(1 for _ in steps())
    if len(idx) < total:
        raise SystemExit(f"incomplete: {len(idx)}/{total}")
    ple_idx_path = os.path.join(M.SRC_DIR, "tensors_ple.json")
    ple = None
    if os.path.exists(ple_idx_path):
        with open(ple_idx_path) as f:
            ple = json.load(f)
        idx[ple["name"]] = {k: ple[k] for k in ("shape", "dtype", "offset", "nbytes")}
    reader = gguf.GGUFReader(M.SRC)
    w = gguf.GGUFWriter(OUT, "qwen4exp", use_temp_file=False)
    M.copy_metadata(w, reader)
    for name, rec in idx.items():
        ne = rec["shape"]
        bs = list(reversed(ne))
        bs[-1] = rec["nbytes"] // int(np.prod(ne[1:])) if len(ne) > 1 else rec["nbytes"]
        w.add_tensor_info(name, bs, np.uint8, rec["nbytes"], raw_dtype=QT(rec["dtype"]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.write_padding(w.fout[0], w.fout[0].tell())
    w.fout[0].flush()
    with open(BIN, "rb") as fb, open(os.path.join(M.SRC_DIR, "tensors_ple.bin"), "rb") as fp:
        for name, rec in idx.items():
            fh = fp if name == "per_layer_token_embd.weight" else fb
            off, left = rec["offset"], rec["nbytes"] + (-rec["nbytes"]) % 32
            while left > 0:
                n = os.sendfile(w.fout[0].fileno(), fh.fileno(), off, left)
                if n == 0:
                    raise IOError("sendfile stalled: " + name)
                off += n
                left -= n
    print("wrote", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dump"
    if cmd == "dump":
        sys.exit(dump(int(sys.argv[2]) if len(sys.argv) > 2 else 400))
    assemble()
