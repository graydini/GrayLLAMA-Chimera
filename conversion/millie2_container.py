#!/usr/bin/env python3
"""Convert the Millie-2-Ternary release container into a GGUF this fork loads.

The release keeps q4 in 512-weight superblocks and ternary in 4096-weight
superblocks.  ggml requires ne[0] to be a multiple of the block size, so:
  * q4 superblocks (512) map byte-for-byte onto GGML_TYPE_Q4_MILLIE2,
  * ternary groups (128) are re-packed into 256-element blocks that carry two
    fp16 group scales (GGML_TYPE_TQ_MILLIE2G); mask/sign bytes are copied.
Everything else is copied as BF16/F32 and renamed to the qwen4exp tensor names
the fork's loader already understands.
"""
import json
import mmap
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gguf-py"))
import gguf
from gguf.constants import GGMLQuantizationType as QT, GGUFValueType as VT

SRC_DIR = os.environ.get("MILLIE2_DIR", os.path.join(os.path.expanduser("~"), "models", "Millie-2-Ternary"))
SRC = os.path.join(SRC_DIR, "Millie-2-Ternary.gguf")
OUT = os.path.join(SRC_DIR, "Millie-2-Ternary-fork.gguf")

MAN = json.load(open(os.path.join(SRC_DIR, "manifest.json")))
TENSORS = MAN["tensors"]
PRE = "model.language_model."

# release group geometry
REL_TERN_BLOCK = 4096
REL_TERN_BYTES = 802
REL_TERN_GROUPS = 32
GROUP_BYTES = 24
NEW_TERN_BLOCK = 128          # 1 release group
NEW_TERN_BYTES = 28

# tensor name map: HF suffix (after "layers.N.") -> fork name (without blk.N.)
LAYER_MAP = {
    "attn_hyper_connection.hc_norm.weight":          ("hc_attn_norm.weight", None),
    "attn_hyper_connection.input_mix_weight_down.weight": ("hc_attn_down.weight", None),
    "attn_hyper_connection.input_mix_weight_up.weight":   ("hc_attn_up.weight", None),
    "attn_hyper_connection.block_inject_weight.weight":   ("hc_attn_inject.weight", None),
    "mlp_hyper_connection.hc_norm.weight":           ("hc_ffn_norm.weight", None),
    "mlp_hyper_connection.input_mix_weight_down.weight":  ("hc_ffn_down.weight", None),
    "mlp_hyper_connection.input_mix_weight_up.weight":    ("hc_ffn_up.weight", None),
    "mlp_hyper_connection.block_inject_weight.weight":    ("hc_ffn_inject.weight", None),
    "linear_attn.in_proj_qkv.weight":                ("attn_qkv.weight", None),
    "linear_attn.in_proj_z.weight":                  ("attn_gate.weight", None),
    "linear_attn.in_proj_a.weight":                  ("ssm_alpha.weight", None),
    "linear_attn.in_proj_b.weight":                  ("ssm_beta.weight", None),
    "linear_attn.out_proj.weight":                   ("ssm_out.weight", None),
    "linear_attn.conv1d.weight":                     ("ssm_conv1d.weight", None),
    "linear_attn.A_log":                             ("ssm_a", None),
    "linear_attn.dt_bias":                           ("ssm_dt.bias", None),
    "linear_attn.norm.weight":                       ("ssm_norm.weight", None),
    "self_attn.q_proj.weight":                       ("attn_q.weight", None),
    "self_attn.k_proj.weight":                       ("attn_k.weight", None),
    "self_attn.v_proj.weight":                       ("attn_v.weight", None),
    "self_attn.o_proj.weight":                       ("attn_output.weight", None),
    "self_attn.q_norm.weight":                       ("attn_q_norm.weight", None),
    "self_attn.k_norm.weight":                       ("attn_k_norm.weight", None),
    "self_attn.indexer.q_layernorm.weight":          ("indexer.q_norm.weight", None),
    "self_attn.indexer.k_layernorm.weight":          ("indexer.k_norm.weight", None),
    "mlp.gate.weight":                               ("ffn_gate_inp.weight", None),
    "mlp.experts.gate_up_proj":                      ("ffn_gate_up_exps.weight", None),
    "mlp.experts.down_proj":                         ("ffn_down_exps.weight", None),
    "mlp.shared_expert.gate_proj.weight":            ("ffn_gate_shexp.weight", None),
    "mlp.shared_expert.up_proj.weight":              ("ffn_up_shexp.weight", None),
    "mlp.shared_expert.down_proj.weight":            ("ffn_down_shexp.weight", None),
    "mlp.shared_expert_gate.weight":                 ("ffn_gate_inp_shexp.weight", None),
}

TOP_MAP = {
    "embed_tokens.weight":                           "token_embd.weight",
    "lm_head.weight":                                "output.weight",
    "hyper_connection_mixer.hc_norm.weight":         "output_hc_norm.weight",
    "hyper_connection_mixer.input_mix_weight_down.weight": "output_hc_down.weight",
    "hyper_connection_mixer.input_mix_weight_up.weight":   "output_hc_up.weight",
}

SKIP_PREFIX = ("ple.", "vision", "mtp", "audio")
LIMIT = int(os.environ.get("MILLIE_LIMIT", "0"))


def logical_ne(shape):
    return tuple(reversed(shape))


class Source:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def bytes(self, off, n):
        return np.frombuffer(self.mm, dtype=np.uint8, count=n, offset=off)

    def array(self, name):
        e = TENSORS[name]
        return self.bytes(e["offset"], e["nbytes"])


def reorder_ternary(src_bytes, nelements):
    """Repack 4096-element release superblocks into 256-element blocks."""
    nblocks = nelements // NEW_TERN_BLOCK
    nsupers = nelements // REL_TERN_BLOCK
    assert len(src_bytes) == nsupers * REL_TERN_BYTES, (len(src_bytes), nsupers)
    src_dt = np.dtype([("d", "<f2"), ("sc", "i1", (REL_TERN_GROUPS,)), ("qs", "u1", (REL_TERN_GROUPS * GROUP_BYTES,))])
    out_dt = np.dtype([("d", "<f2", (1,)), ("sc", "i1", (1,)), ("pad", "u1"), ("qs", "u1", (GROUP_BYTES,))])
    src = np.frombuffer(src_bytes, dtype=src_dt, count=nsupers)
    dst = np.empty(nblocks, dtype=out_dt)
    dst["d"] = np.repeat(src["d"].astype(np.float16), REL_TERN_GROUPS).reshape(nblocks, 1)
    dst["sc"] = src["sc"].reshape(nblocks, 1)
    dst["qs"] = src["qs"].reshape(nblocks, GROUP_BYTES)
    return dst.view(np.uint8)


REL_Q4_BLOCK = 512
REL_Q4_BYTES = 290
REL_Q4_GROUPS = 32
Q4_GROUP_BYTES = 8
NEW_Q4_BLOCK = 64          # 4 release groups
NEW_Q4_BYTES = 44


def reorder_q4(src_bytes, nelements):
    """Repack 512-element release superblocks into 64-element blocks."""
    nblocks = nelements // NEW_Q4_BLOCK
    nsupers = nelements // REL_Q4_BLOCK
    assert len(src_bytes) == nsupers * REL_Q4_BYTES, (len(src_bytes), nsupers)
    src_dt = np.dtype([("d", "<f2"), ("sc", "i1", (REL_Q4_GROUPS,)), ("qs", "u1", (REL_Q4_GROUPS * Q4_GROUP_BYTES,))])
    out_dt = np.dtype([("d", "<f2", (4,)), ("sc", "i1", (4,)), ("qs", "u1", (4 * Q4_GROUP_BYTES,))])
    src = np.frombuffer(src_bytes, dtype=src_dt, count=nsupers)
    dst = np.empty(nblocks, dtype=out_dt)
    dst["d"] = np.repeat(src["d"].astype(np.float16), REL_Q4_GROUPS).reshape(-1, 4)
    dst["sc"] = src["sc"].reshape(-1, 4)
    dst["qs"] = src["qs"].reshape(-1, 4 * Q4_GROUP_BYTES)
    return dst.view(np.uint8)


def copy_metadata(w, reader):
    # ---- tokenizer / general metadata copied verbatim ----
    for name, fld in reader.fields.items():
        if name in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"):
            continue
        if not (name.startswith("tokenizer.") or name == "general.name"):
            continue
        try:
            types = fld.types
            vals = fld.contents()
            if types[0] == VT.ARRAY:
                sub = types[1]
                if sub == VT.STRING:
                    w.add_array(name, [v.encode() if isinstance(v, str) else v for v in vals])
                else:
                    w.add_array(name, vals)
            elif types[0] == VT.STRING:
                w.add_string(name, vals if isinstance(vals, str) else vals.decode())
            elif types[0] == VT.BOOL:
                w.add_bool(name, bool(vals))
            elif types[0] == VT.UINT32:
                w.add_uint32(name, int(vals))
            elif types[0] == VT.INT32:
                w.add_int32(name, int(vals))
            elif types[0] == VT.UINT64:
                w.add_uint64(name, int(vals))
            elif types[0] == VT.FLOAT32:
                w.add_float32(name, float(vals))
            else:
                print("skip kv", name, types[0])
        except Exception as exc:               # noqa: BLE001
            print("kv copy failed", name, exc)

    tok = reader.get_field("tokenizer.ggml.tokens").contents()
    typ = reader.get_field("tokenizer.ggml.token_type").contents()
    mrg = reader.get_field("tokenizer.ggml.merges").contents()
    w.add_token_list([t.encode() if isinstance(t, str) else t for t in tok])
    w.add_token_types([int(t) for t in typ])
    w.add_token_merges([m.encode() if isinstance(m, str) else m for m in mrg])
    if "tokenizer.ggml.pre" not in reader.fields:
        w.add_string("tokenizer.ggml.pre", "qwen2")
    print("tokenizer:", len(tok), "tokens,", len(mrg), "merges", flush=True)

    # ---- hparams ----
    w.add_context_length(262144)
    w.add_embedding_length(2560)
    w.add_block_count(48)
    w.add_feed_forward_length(640)
    w.add_head_count(24)
    w.add_head_count_kv(2)
    w.add_key_length(256)
    w.add_value_length(256)
    w.add_vocab_size(248320)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(10_000_000.0)
    w.add_rope_dimension_count(64)
    w.add_rope_dimension_sections([11, 11, 10, 0])
    w.add_full_attention_interval(4)
    w.add_expert_count(512)
    w.add_expert_used_count(10)
    w.add_expert_feed_forward_length(640)
    w.add_expert_shared_feed_forward_length(640)
    w.add_hyper_connection_count(4)
    w.add_hyper_connection_low_rank(320)
    w.add_indexer_head_count(4)
    w.add_indexer_key_length(128)
    w.add_indexer_top_k(2048)
    w.add_attention_compress_ratios([4 if i % 4 == 3 else 0 for i in range(48)])
    w.add_ssm_conv_kernel(4)
    w.add_ssm_inner_size(6144)
    w.add_ssm_state_size(128)
    w.add_ssm_time_step_rank(48)
    w.add_ssm_group_count(16)

    # ---- PLE (n-gram hash embeddings) ----
    offs = np.frombuffer(Source(SRC).array("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"), dtype="<i8")
    vocab = np.frombuffer(Source(SRC).array("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"), dtype="<i8")
    mult = np.frombuffer(Source(SRC).array("model.language_model.layers.1.ple.ple_embedding.layer_multipliers"), dtype="<i8")
    w.add_uint32("qwen4exp.embedding_length_per_layer_input", 160)
    from gguf.constants import GGUFValueType as _VT
    w.add_key_value("qwen4exp.ple.layers", [1], _VT.ARRAY, _VT.UINT32)
    w.add_uint32("qwen4exp.ple.ngram_size", 3)
    w.add_uint32("qwen4exp.ple.heads_per_ngram", 8)
    w.add_uint32("qwen4exp.ple.conv_kernel", 4)
    w.add_key_value("qwen4exp.ple.layer_multipliers", [int(x) for x in mult], _VT.ARRAY, _VT.UINT64)
    w.add_key_value("qwen4exp.ple.head_offsets", [int(x) for x in offs], _VT.ARRAY, _VT.UINT64)
    w.add_key_value("qwen4exp.ple.head_vocab_sizes", [int(x) for x in vocab], _VT.ARRAY, _VT.UINT64)
    w.add_uint32("qwen4exp.ple.eos_token_id", 248044)
    w.add_uint32("qwen4exp.ple.image_token_id", 248056)



def main():
    src = Source(SRC)
    reader = gguf.GGUFReader(SRC)
    w = gguf.GGUFWriter(OUT, "qwen4exp")

    copy_metadata(w, reader)

    written = []
    skipped = []
    stop = False

    def emit(name, src_name, ne, out_name=None):
        nonlocal stop
        if LIMIT and len(written) >= LIMIT:
            stop = True
            return
        e = TENSORS[src_name]
        nb = e["nbytes"]
        n_el = int(np.prod(ne))
        kind = e["kind"]
        if kind == "ternary":
            assert n_el % NEW_TERN_BLOCK == 0, (src_name, ne)
            raw = reorder_ternary(src.array(src_name), n_el)
            dtype = int(QT.TQ_MILLIE2G)
            assert len(raw) == n_el // NEW_TERN_BLOCK * NEW_TERN_BYTES, (src_name, len(raw), n_el)
        elif kind == "q4":
            assert n_el % NEW_Q4_BLOCK == 0, (src_name, ne)
            raw = reorder_q4(src.array(src_name), n_el)
            dtype = int(QT.Q4_MILLIE2G)
            assert len(raw) == n_el // NEW_Q4_BLOCK * NEW_Q4_BYTES, (src_name, len(raw), n_el)
        else:
            raw = src.array(src_name)
            if nb == n_el * 2:
                dtype = int(QT.BF16)
            elif nb == n_el * 4:
                dtype = int(QT.F32)
            elif nb == n_el * 8:
                dtype = int(QT.I64)
            elif nb == n_el:
                dtype = int(QT.I8)
            else:
                raise ValueError(f"raw size mismatch {src_name}: {nb} vs {n_el}")
        if kind not in ("q4", "ternary"):
            assert len(raw) == nb, (src_name, len(raw), nb)
        byte_shape = list(reversed(ne))
        byte_shape[-1] = len(raw) // int(np.prod(ne[1:])) if len(ne) > 1 else len(raw)
        w.add_tensor(out_name or name, raw, raw_shape=byte_shape, raw_dtype=QT(dtype))
        written.append(name)
        if LIMIT and len(written) >= LIMIT:
            stop = True

    # top level
    for suffix, target in TOP_MAP.items():
        sname = PRE + suffix
        if sname not in TENSORS:
            continue
        e = TENSORS[sname]
        emit(target, sname, logical_ne(e["logical_shape"]), target)
        if stop:
            break

    # layers
    for il in range(48):
        if stop:
            break
        for suffix, (target, _) in LAYER_MAP.items():
            sname = f"{PRE}layers.{il}.{suffix}"
            if sname not in TENSORS:
                continue
            e = TENSORS[sname]
            ne = logical_ne(e["logical_shape"])
            if target == "ssm_conv1d.weight":
                ne = (e["logical_shape"][-1], e["logical_shape"][0])
            elif target == "ffn_gate_inp_shexp.weight":
                ne = (max(e["logical_shape"]),)
            emit(f"blk.{il}.{target}", sname, ne)
            if stop:
                break

        # indexer q/k projection lives fused in the checkpoint: [640, 2560]
        sname = f"{PRE}layers.{il}.self_attn.indexer.index_qk_proj.weight"
        if sname in TENSORS:
            e = TENSORS[sname]
            q = int(e["logical_shape"][0])           # 640
            n_in = int(e["logical_shape"][1])        # 2560
            raw = src.array(sname)
            per_row = len(raw) // q
            q_rows = 512
            w.add_tensor(f"blk.{il}.indexer_q_proj.weight", raw[: q_rows * per_row],
                         raw_shape=[q_rows, n_in * 2], raw_dtype=QT.BF16)
            w.add_tensor(f"blk.{il}.indexer_k_proj.weight", raw[q_rows * per_row:],
                         raw_shape=[q - q_rows, n_in * 2], raw_dtype=QT.BF16)

    skipped = [n for n in TENSORS if not any(n.startswith(PRE + s) for s in TOP_MAP) and ".layers." not in n[len(PRE):]]
    print(f"tensors written: {len(written)}")
    print(f"layer-1 PLE / vision / mtp tensors left out: {len(TENSORS) - len(written) - 3}")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
