#!/usr/bin/env python3
"""Convert the Jeveration checkpoint and its public companion weights to the
three GGUF files used by GrayLLAMA's native tools/jeveration engine.

  jeveration-head.gguf   image/dense head weights (checkpoint ema)
  jeveration-lora.gguf   llama.cpp LoRA adapter for the qwen35 backbone
  jeveration-codec.gguf  TA-TiTok decoders, CLIP text tower, codebook

The layout is documented in tools/jeveration/.  Run with the Jeveration venv
python (the download script sets JEVERATION_ROOT and JEVERATION_GGUF_OUT).
"""
import json
import os
import re
import sys

import numpy as np
import torch

import gguf
from gguf import GGUFWriter, GGUFValueType, GGMLQuantizationType
from gguf.quants import quantize

_HOME = os.path.expanduser("~")
_CACHE = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.join(_HOME, ".cache")), "grayllama")
_JEVERATION_ROOT = os.path.join(_HOME, "Jeveration")
_JEVERATION_OUT = os.path.join(_HOME, "jeveration-gguf")
JEV_ROOT = os.environ.get("JEVERATION_ROOT", _JEVERATION_ROOT if os.path.isdir(_JEVERATION_ROOT) else os.path.join(_CACHE, "Jeveration"))
OUT_DIR = os.environ.get("JEVERATION_GGUF_OUT", _JEVERATION_OUT if os.path.isdir(_JEVERATION_OUT) else os.path.join(_CACHE, "jeveration-gguf"))
SANITIZE = True


def q8(arr):
    """Quantize a float32 numpy array to GGUF Q8_0.  Returns (bytes, raw_shape, raw_dtype)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    q = quantize(a, GGMLQuantizationType.Q8_0)
    return q, a.shape, GGMLQuantizationType.Q8_0


def add_writer_tensor(w, name, arr, quantize_2d=False):
    a = np.asarray(arr)
    if a.dtype != np.float32 and a.dtype != np.int64 and a.dtype != np.uint8:
        a = a.astype(np.float32)
    if quantize_2d and a.ndim == 2 and a.shape[-1] % 32 == 0:
        q, raw_shape, raw_dtype = q8(a)
        w.add_tensor(name, q, raw_dtype=raw_dtype)
    else:
        w.add_tensor(name, a)
    return a


def write_gguf(path, arch, meta, tensors):
    """meta: list of (key, value, type); tensors: list of (name, array, quantize_2d)."""
    tmp = path + ".tmp"
    w = GGUFWriter(tmp, arch=arch)
    w.add_architecture()
    for key, val, vtype in meta:
        if vtype == GGUFValueType.UINT32:
            w.add_uint32(key, int(val))
        elif vtype == GGUFValueType.FLOAT32:
            w.add_float32(key, float(val))
        elif vtype == GGUFValueType.STRING:
            w.add_string(key, str(val))
        else:
            w.add_key_value(key, val, vtype)
    for name, arr, quant in tensors:
        add_writer_tensor(w, name, arr, quantize_2d=quant)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, path)
    print("wrote %s (%d tensors, %.1f MiB)" % (path, len(tensors), os.path.getsize(path) / 1048576.0))


# ---------------------------------------------------------------------------------------------
# 1. head
# ---------------------------------------------------------------------------------------------
def convert_head(sd, lat_mean, lat_std):
    meta = [
        ("jeveration.n_codes", 128, GGUFValueType.UINT32),
        ("jeveration.code_dim", 64, GGUFValueType.UINT32),
        ("jeveration.codebook_size", 8192, GGUFValueType.UINT32),
        ("jeveration.hidden", int(sd["z_pos"].shape[1]), GGUFValueType.UINT32),
        ("jeveration.head_width", 2048, GGUFValueType.UINT32),
        ("jeveration.head_depth", 8, GGUFValueType.UINT32),
        ("jeveration.head_heads", 16, GGUFValueType.UINT32),
        ("jeveration.cond_dim", 512, GGUFValueType.UINT32),
        ("jeveration.time_dim", 256, GGUFValueType.UINT32),
        ("jeveration.dense_grid_h", 18, GGUFValueType.UINT32),
        ("jeveration.dense_grid_w", 24, GGUFValueType.UINT32),
        ("jeveration.dense_n", 432, GGUFValueType.UINT32),
        ("jeveration.dense_sub", 8, GGUFValueType.UINT32),
        ("jeveration.dense_head_width", 1024, GGUFValueType.UINT32),
    ]
    # source key -> output name
    mapping = {
        "z_in.weight": "head.z_in.weight",
        "z_in.bias": "head.z_in.bias",
        "z_pos": "head.z_pos",
        "mask_emb": "head.mask_emb",
        "t_mlp.net.0.weight": "head.t_mlp.0.weight",
        "t_mlp.net.0.bias": "head.t_mlp.0.bias",
        "t_mlp.net.2.weight": "head.t_mlp.2.weight",
        "t_mlp.net.2.bias": "head.t_mlp.2.bias",
        "h_mlp.net.0.weight": "head.h_mlp.0.weight",
        "h_mlp.net.0.bias": "head.h_mlp.0.bias",
        "h_mlp.net.2.weight": "head.h_mlp.2.weight",
        "h_mlp.net.2.bias": "head.h_mlp.2.bias",
        "cond.net.0.weight": "head.cond.0.weight",
        "cond.net.0.bias": "head.cond.0.bias",
        "cond.net.2.weight": "head.cond.2.weight",
        "cond.net.2.bias": "head.cond.2.bias",
        "head.inp.weight": "head.inp.weight",
        "head.inp.bias": "head.inp.bias",
        "head.zin.weight": "head.zin.weight",
        "head.zin.bias": "head.zin.bias",
        "head.pos": "head.pos",
        "head.ada_f.weight": "head.ada_f.weight",
        "head.ada_f.bias": "head.ada_f.bias",
        "head.out.weight": "head.out.weight",
        "head.out.bias": "head.out.bias",
        "code_head.weight": "head.code_head.weight",
        "code_head.bias": "head.code_head.bias",
        "code_wide.weight": "head.code_wide.weight",
        "code_wide.bias": "head.code_wide.bias",
        "dense_queries": "head.dense_queries",
        "dense_q_vis.weight": "head.dense_q_vis.weight",
        "dense_q_vis.bias": "head.dense_q_vis.bias",
    }
    for task in ("seg", "depth", "normal"):
        for i in (0, 2):
            mapping["dense_heads.%s.%d.weight" % (task, i)] = "head.dense_heads.%s.%d.weight" % (task, i)
            mapping["dense_heads.%s.%d.bias" % (task, i)] = "head.dense_heads.%s.%d.bias" % (task, i)
    for i in range(8):
        for src, dst in (
            ("qkv.weight", "qkv.weight"), ("qkv.bias", "qkv.bias"),
            ("proj.weight", "proj.weight"), ("proj.bias", "proj.bias"),
            ("mlp.0.weight", "mlp.0.weight"), ("mlp.0.bias", "mlp.0.bias"),
            ("mlp.2.weight", "mlp.2.weight"), ("mlp.2.bias", "mlp.2.bias"),
            ("ada.weight", "ada.weight"), ("ada.bias", "ada.bias"),
        ):
            mapping["head.blocks.%d.%s" % (i, src)] = "head.blocks.%d.%s" % (i, dst)

    tensors = []
    missing = []
    used = set()
    for src, dst in mapping.items():
        if src not in sd:
            missing.append(src)
            continue
        v = sd[src]
        used.add(src)
        tensors.append((dst, v.detach().float().cpu().numpy(), dst.endswith(".weight") and v.ndim == 2))
    if missing:
        raise SystemExit("head: missing source tensors: %s" % missing[:10])
    tensors.append(("head.lat_mean", lat_mean.detach().float().cpu().numpy(), False))
    tensors.append(("head.lat_std", lat_std.detach().float().cpu().numpy(), False))
    # sanity: no unconverted non-lm tensor left
    leftovers = [k for k in sd.keys() if not k.startswith("lm.") and k not in used]
    print("head: %d source tensors mapped, %d leftovers: %s" % (len(tensors) - 2, len(leftovers), leftovers[:10]))
    write_gguf(os.path.join(OUT_DIR, "jeveration-head.gguf"), "jeveration", meta, tensors)


# ---------------------------------------------------------------------------------------------
# 2. LoRA adapter
# ---------------------------------------------------------------------------------------------
def convert_lora(sd, base_gguf):
    from gguf import GGUFReader

    reader = GGUFReader(base_gguf)
    base_shapes = {t.name: tuple(t.shape) for t in reader.tensors}  # ggml ne order as stored in file
    base_arch = str(reader.fields["general.architecture"].contents()) if "general.architecture" in reader.fields else "qwen35"
    # llama.cpp tensor names -> HF qwen3.5 module path
    hf_to_base = {
        "self_attn.q_proj": "attn_q",
        "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output",
        "linear_attn.in_proj_qkv": "attn_qkv",
        "linear_attn.in_proj_z": "attn_gate",
        "linear_attn.out_proj": "ssm_out",
        "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up",
        "mlp.down_proj": "ffn_down",
    }
    # group by (layer, module)
    pairs = {}
    for k, v in sd.items():
        if not k.startswith("lm.layers."):
            continue
        m = re.match(r"^lm\.layers\.(\d+)\.(.+)\.(lora_A|lora_B)$", k)
        if not m:
            continue
        layer = int(m.group(1))
        mod = m.group(2)
        which = m.group(3)
        pairs.setdefault((layer, mod), {})[which] = v
    meta = [
        ("general.type", "adapter", GGUFValueType.STRING),
        ("general.architecture", base_arch, GGUFValueType.STRING),
        ("adapter.type", "lora", GGUFValueType.STRING),
        ("adapter.lora.alpha", 256.0, GGUFValueType.FLOAT32),
    ]
    tensors = []
    errors = []
    for (layer, mod), ab in sorted(pairs.items()):
        if "lora_A" not in ab or "lora_B" not in ab:
            errors.append("incomplete pair layer %d %s" % (layer, mod))
            continue
        short = hf_to_base.get(mod)
        if short is None:
            errors.append("unknown module %s" % mod)
            continue
        tname = "blk.%d.%s.weight" % (layer, short)
        if tname not in base_shapes:
            errors.append("base tensor missing: %s" % tname)
            continue
        at = ab["lora_A"].detach().float().cpu()  # [rank, in]
        bt = ab["lora_B"].detach().float().cpu()  # [out, rank]
        # The qwen35 GGUF stores the linear-attention V heads tiled as (ratio, k_heads, head_v_dim).
        # The checkpoint LoRA is in the HF grouped order (k_heads, ratio, head_v_dim); llama.cpp adds
        # the LoRA delta in the GGUF weight layout, so put those tensors in the tiled layout too.
        K_H, V_R, HEAD_V = 16, 2, 128
        if mod == "linear_attn.in_proj_qkv":
            qk = 2 * K_H * HEAD_V
            bv = bt[qk:].reshape(K_H, V_R, HEAD_V, bt.shape[1]).permute(1, 0, 2, 3).reshape(qk, bt.shape[1])
            bt = torch.cat([bt[:qk], bv], 0)
        elif mod == "linear_attn.in_proj_z":
            bt = bt.reshape(K_H, V_R, HEAD_V, bt.shape[1]).permute(1, 0, 2, 3).reshape(bt.shape[0], bt.shape[1])
        elif mod == "linear_attn.out_proj":
            at = at.reshape(at.shape[0], K_H, V_R, HEAD_V).permute(0, 2, 1, 3).reshape(at.shape[0], at.shape[1])
        a = at.numpy()
        b = bt.numpy()
        bshape = base_shapes[tname]  # ggml ne order: (in, out)
        if a.shape[1] != bshape[0] or b.shape[0] != bshape[1] or a.shape[0] != b.shape[1]:
            errors.append("shape mismatch %s: a=%s b=%s base=%s" % (tname, a.shape, b.shape, bshape))
            continue
        # Q8_0 for the quantized-weights-only rule
        qa, raw_a, da = q8(a)
        qb, raw_b, db = q8(b)
        tensors.append((tname + ".lora_a", qa, da))
        tensors.append((tname + ".lora_b", qb, db))
    if errors:
        raise SystemExit("lora errors:\n" + "\n".join(errors[:30]))

    path = os.path.join(OUT_DIR, "jeveration-lora.gguf")
    tmp = path + ".tmp"
    w = GGUFWriter(tmp, arch=base_arch)
    for key, val, vtype in meta:
        if vtype == GGUFValueType.STRING:
            w.add_string(key, str(val))
        elif vtype == GGUFValueType.FLOAT32:
            w.add_float32(key, float(val))
    for name, q, raw_dtype in tensors:
        w.add_tensor(name, q, raw_dtype=raw_dtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, path)
    print("wrote %s (%d tensors, %.1f MiB)" % (path, len(tensors), os.path.getsize(path) / 1048576.0))
    return [t[0] for t in tensors]


# ---------------------------------------------------------------------------------------------
# 3. codec (codebook + CLIP text tower + plain decoder + source decoder)
# ---------------------------------------------------------------------------------------------
def convert_codec():
    from safetensors import safe_open

    meta = [
        ("jeveration_codec.image_size", 512, GGUFValueType.UINT32),
        ("jeveration_codec.grid_size", 32, GGUFValueType.UINT32),
        ("jeveration_codec.patch_size", 16, GGUFValueType.UINT32),
        ("jeveration_codec.width", 1024, GGUFValueType.UINT32),
        ("jeveration_codec.layers", 24, GGUFValueType.UINT32),
        ("jeveration_codec.heads", 16, GGUFValueType.UINT32),
        ("jeveration_codec.token_size", 64, GGUFValueType.UINT32),
        ("jeveration_codec.text_context", 77, GGUFValueType.UINT32),
        ("jeveration_codec.text_dim", 768, GGUFValueType.UINT32),
        ("jeveration_codec.codebook_size", 8192, GGUFValueType.UINT32),
        ("jeveration_codec.clip_layers", 12, GGUFValueType.UINT32),
        ("jeveration_codec.clip_width", 768, GGUFValueType.UINT32),
        ("jeveration_codec.clip_heads", 12, GGUFValueType.UINT32),
        ("jeveration_codec.clip_vocab", 49408, GGUFValueType.UINT32),
    ]
    tensors = []

    # codebook
    with safe_open(os.path.join(JEV_ROOT, "models/tatitok/model.safetensors"), "pt") as f:
        cb = f.get_tensor("quantize.embedding.weight").float().cpu().numpy()
    tensors.append(("codec.codebook", cb, False))

    # CLIP text tower
    with safe_open(os.path.join(JEV_ROOT, "models/clip/open_clip_model.safetensors"), "pt") as f:
        keys = list(f.keys())

        def gt(name):
            return f.get_tensor(name).float().cpu().numpy()

        tensors.append(("clip.token_embedding.weight", gt("token_embedding.weight"), True))
        tensors.append(("clip.positional_embedding", gt("positional_embedding"), False))
        tensors.append(("clip.ln_final.weight", gt("ln_final.weight"), False))
        tensors.append(("clip.ln_final.bias", gt("ln_final.bias"), False))
        for i in range(12):
            src = "transformer.resblocks.%d." % i
            dst = "clip.resblocks.%d." % i
            for suffix in ("ln_1.weight", "ln_1.bias",
                           "attn.in_proj_weight", "attn.in_proj_bias",
                           "attn.out_proj.weight", "attn.out_proj.bias",
                           "ln_2.weight", "ln_2.bias",
                           "mlp.c_fc.weight", "mlp.c_fc.bias",
                           "mlp.c_proj.weight", "mlp.c_proj.bias"):
                arr = gt(src + suffix)
                tensors.append((dst + suffix, arr, arr.ndim == 2 and arr.shape[-1] % 32 == 0))

    # decoders
    def add_decoder(prefix, ck):
        for k, v in ck.items():
            if k.startswith("ffn.0."):
                suffix = k[len("ffn.0."):]
                arr = v.float().cpu().numpy()
                if arr.ndim == 4:
                    arr = arr[:, :, 0, 0]  # 1x1 conv -> linear weight [out, in]
            elif k.startswith("ffn.1.") or k.startswith("ffn.2."):
                continue  # Rearrange / none
            elif k in ("class_embedding", "mask_token"):
                arr = v.float().cpu().numpy().reshape(-1)
            else:
                arr = v.float().cpu().numpy()
            quant = arr.ndim == 2 and arr.shape[-1] % 32 == 0 and k.endswith(("weight",))
            tensors.append((prefix + k, arr, quant))

    dec = torch.load(os.path.join(JEV_ROOT, "weights/decoder512.pt"), map_location="cpu", mmap=True, weights_only=True)["ema_plain"]
    add_decoder("dec.", dec)
    del dec
    sdec = torch.load(os.path.join(JEV_ROOT, "weights/source_decoder512.pt"), map_location="cpu", mmap=True, weights_only=True)["ema_plain"]
    add_decoder("sdec.", sdec)
    del sdec

    write_gguf(os.path.join(OUT_DIR, "jeveration-codec.gguf"), "jeveration_codec", meta, tensors)


# ---------------------------------------------------------------------------------------------
# reference dumps
# ---------------------------------------------------------------------------------------------
def dump_refs():
    """Python reference outputs for the C++ engine checks (CPU, float32)."""
    import torch.nn as nn
    import torch.nn.functional as F

    ref_dir = os.path.join(OUT_DIR, "ref")
    os.makedirs(ref_dir, exist_ok=True)
    sys.path.insert(0, JEV_ROOT)
    from jeveration import config as jconfig
    from jeveration.images import to_uint8
    from jeveration.tokenizer import ImageCodec
    from jeveration.third_party.tatitok.modeling.modules.blocks import TATiTokDecoder
    from omegaconf import OmegaConf

    ck = torch.load(os.path.join(JEV_ROOT, "weights/jeveration.pt"), map_location="cpu", mmap=True, weights_only=True)
    sd = ck["ema"]

    class TimeMLP(nn.Module):
        def __init__(self, hidden, dim=256):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

        def forward(self, t):
            half = 256 // 2
            freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, dtype=torch.float32) / half)
            ang = t.float()[:, None] * freqs[None]
            return self.net(torch.cat([torch.sin(ang), torch.cos(ang)], 1))

    class CondEmbed(nn.Module):
        def __init__(self, dim=512, freq=256):
            super().__init__()
            self.freq = freq
            self.net = nn.Sequential(nn.Linear(5 * freq, dim), nn.SiLU(), nn.Linear(dim, dim))

        def forward(self, t):
            def sinusoid(x, dim):
                half = dim // 2
                freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, dtype=torch.float32) / half)
                ang = x.float()[:, None] * freqs[None]
                return torch.cat([torch.sin(ang), torch.cos(ang)], 1)
            zero, one = torch.zeros_like(t), torch.ones_like(t)
            return self.net(torch.cat([sinusoid(p, self.freq) for p in (t, zero, zero, zero, one)], 1))

    class HeadBlock(nn.Module):
        def __init__(self, width=2048, heads=16, cdim=512):
            super().__init__()
            self.heads = heads
            self.qkv = nn.Linear(width, 3 * width)
            self.proj = nn.Linear(width, width)
            self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(approximate="tanh"), nn.Linear(4 * width, width))
            self.ada = nn.Linear(cdim, 6 * width)

        def forward(self, x, c):
            b, n, w = x.shape
            sh1, sc1, g1, sh2, sc2, g2 = self.ada(F.silu(c)).unsqueeze(1).chunk(6, dim=-1)
            h = F.layer_norm(x, (w,), eps=1e-6) * (1 + sc1) + sh1
            q, k, v = self.qkv(h).view(b, n, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v)
            x = x + g1 * self.proj(a.transpose(1, 2).reshape(b, n, w))
            h = F.layer_norm(x, (w,), eps=1e-6) * (1 + sc2) + sh2
            return x + g2 * self.mlp(h)

    class ImageHead(nn.Module):
        def __init__(self, in_dim=2560, code_dim=64, n_tok=128, width=2048, depth=8, heads=16, cdim=512):
            super().__init__()
            self.inp = nn.Linear(in_dim, width)
            self.zin = nn.Linear(code_dim, width)
            self.pos = nn.Parameter(torch.zeros(n_tok, width))
            self.blocks = nn.ModuleList([HeadBlock(width, heads, cdim) for _ in range(depth)])
            self.ada_f = nn.Linear(cdim, 2 * width)
            self.out = nn.Linear(width, code_dim)

        def forward(self, hq, state, c):
            x = self.inp(hq) + self.zin(state) + self.pos
            for blk in self.blocks:
                x = blk(x, c)
            sh, sc = self.ada_f(F.silu(c)).unsqueeze(1).chunk(2, dim=-1)
            u = F.layer_norm(x, (x.shape[-1],), eps=1e-6) * (1 + sc) + sh
            return self.out(u), u

    def copy_from(module, src_prefix, dst_prefix=""):
        for name, p in module.named_parameters():
            src = src_prefix + name[len(dst_prefix):] if dst_prefix else src_prefix + name
            if src not in sd:
                raise KeyError(src)
            p.data.copy_(sd[src].float())

    t_mlp, h_mlp, cond, head = TimeMLP(2560), TimeMLP(2560), CondEmbed(), ImageHead()
    copy_from(t_mlp, "t_mlp.")
    copy_from(h_mlp, "h_mlp.")
    copy_from(cond, "cond.")
    copy_from(head, "head.")
    code_head, code_wide = nn.Linear(64, 8192), nn.Linear(2048, 8192)
    copy_from(code_head, "code_head.")
    copy_from(code_wide, "code_wide.")

    rng = np.random.RandomState(1234)
    hq = rng.randn(1, 128, 2560).astype(np.float32)
    state = rng.randn(1, 128, 64).astype(np.float32) * 0.05
    t = torch.tensor([0.3], dtype=torch.float32)
    with torch.no_grad():
        c = cond(t)
        proj, u = head(torch.from_numpy(hq), torch.from_numpy(state), c)
        logits = code_head(proj.float()) + code_wide(u.float())
    np.save(os.path.join(ref_dir, "head_hq.npy"), hq)
    np.save(os.path.join(ref_dir, "head_state.npy"), state)
    np.save(os.path.join(ref_dir, "head_t.npy"), np.array([0.3], dtype=np.float32))
    np.save(os.path.join(ref_dir, "head_logits.npy"), logits.float().cpu().numpy())

    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(
        jconfig.CLIP_ARCH, force_quick_gelu=True,
        pretrained=os.path.join(JEV_ROOT, "models/clip/open_clip_model.safetensors"))
    del model.visual
    model.transformer.batch_first = False
    model.eval()
    text = "Generate an image: a red apple"
    tok = open_clip.get_tokenizer(jconfig.CLIP_ARCH)
    with torch.no_grad():
        ids = tok([text])
        x = model.token_embedding(ids) + model.positional_embedding
        x = model.transformer(x.permute(1, 0, 2), attn_mask=model.attn_mask).permute(1, 0, 2)
        tg = model.ln_final(x)
    np.save(os.path.join(ref_dir, "text_guidance.npy"), tg.float().cpu().numpy()[0])
    np.save(os.path.join(ref_dir, "clip_ids.npy"), ids.cpu().numpy()[0].astype(np.int64))
    print("CLIP ids:", ids.cpu().numpy()[0].tolist())

    # decoder reference
    cfg = OmegaConf.create(json.load(open(os.path.join(JEV_ROOT, "models/tatitok/config.json"))))
    cfg.dataset.preprocessing.crop_size = 512
    dec = TATiTokDecoder(cfg)
    dec.load_state_dict(torch.load(os.path.join(JEV_ROOT, "weights/decoder512.pt"), map_location="cpu", mmap=True, weights_only=True)["ema_plain"])
    dec.eval()
    with torch.no_grad():
        from safetensors import safe_open
        with safe_open(os.path.join(JEV_ROOT, "models/tatitok/model.safetensors"), "pt") as f:
            cb = f.get_tensor("quantize.embedding.weight").float().cpu().numpy()
        codes = (np.arange(128) % 8192).astype(np.int64)
        z = torch.from_numpy(cb.astype(np.float32))[torch.from_numpy(codes)].float().permute(1, 0).unsqueeze(0).unsqueeze(2)  # [1,64,1,128]
        out = dec(z, torch.from_numpy(tg.float().cpu().numpy()))  # [1,3,512,512]
    np.save(os.path.join(ref_dir, "dec_codes.npy"), codes)
    np.save(os.path.join(ref_dir, "dec_out.npy"), out.float().cpu().numpy()[0])
    np.save(os.path.join(ref_dir, "dec_rgb_u8.npy"), to_uint8(out)[0])
    print("refs written to", ref_dir)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "head", "lora", "codec", "refs"):
        ck = None
        if what in ("all", "head", "lora"):
            ck = torch.load(os.path.join(JEV_ROOT, "weights/jeveration.pt"), map_location="cpu", mmap=True, weights_only=True)
            sd = ck["ema"]
        if what in ("all", "head"):
            convert_head(sd, ck["lat_mean"], ck["lat_std"])
        if what in ("all", "lora"):
            backbone = os.environ.get("JEVERATION_BACKBONE_GGUF")
            if not backbone:
                for directory in (os.path.join(JEV_ROOT, "models"), os.path.expanduser("~/models")):
                    if not os.path.isdir(directory):
                        continue
                    for name in sorted(os.listdir(directory)):
                        low = name.lower()
                        if name.startswith("Qwen3.5-4B") and low.endswith(".gguf") and "-of-" not in name and "mmproj" not in low:
                            candidate = os.path.join(directory, name)
                            if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
                                backbone = candidate
                                break
                    if backbone:
                        break
            if not backbone or not os.path.exists(backbone):
                raise SystemExit("Qwen backbone GGUF not found: %s; set JEVERATION_BACKBONE_GGUF" % backbone)
            convert_lora(sd, backbone)
        if what in ("all", "codec"):
            convert_codec()
        if what in ("all", "refs"):
            dump_refs()


if __name__ == "__main__":
    main()
