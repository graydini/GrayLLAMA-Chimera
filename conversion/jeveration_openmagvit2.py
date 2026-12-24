#!/usr/bin/env python3
"""Convert the public Open-MAGVIT2 tokenizer to the GGUF used by the native
GrayLLAMA Open-MAGVIT2 codec (tools/jeveration/openmagvit2.cpp).

Source checkpoint: TencentARC/Open-MAGVIT2-Tokenizer-256-resolution,
imagenet_256_L.ckpt (Open-MAGVIT2-I-In1k, Apache-2.0).  The EMA weights
(model_ema.*) are used, the same ones the official evaluation uses via
ema_scope().  This is the 16x-downsampling convolutional encoder/decoder with
lookup-free quantization (18 sign bits per token, implicit 2^18 codebook).
Run at 512x512 it gives a 32x32 = 1024-token latent.

The encoder/decoder are saved as F16 convolutions and F32 norms/biases under
enc.* and dec.* tensor names that match the PyTorch module state_dict.
"""
import argparse
import os
import sys

import numpy as np
import torch

import gguf
from gguf import GGUFWriter, GGUFValueType

DEFAULT_REPO = os.path.expanduser("~/openmagvit2-work/repo")
DEFAULT_CKPT = os.path.expanduser("~/openmagvit2-work/ckpt/imagenet_256_L.ckpt")
DEFAULT_OUT = os.path.expanduser("~/openmagvit2-work/openmagvit2-tokenizer.gguf")

DDCONFIG = dict(
    double_z=False, z_channels=18, resolution=256, in_channels=3, out_ch=3,
    ch=128, ch_mult=[1,1,2,2,4], num_res_blocks=4,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("OPENMAGVIT2_REPO", DEFAULT_REPO))
    ap.add_argument("--ckpt", default=os.environ.get("OPENMAGVIT2_CKPT", DEFAULT_CKPT))
    ap.add_argument("--out", default=os.environ.get("OPENMAGVIT2_GGUF", DEFAULT_OUT))
    args = ap.parse_args()

    sys.path.insert(0, args.repo)
    from src.Open_MAGVIT2.modules.diffusionmodules.improved_model import Encoder, Decoder

    enc = Encoder(**DDCONFIG)
    dec = Decoder(**DDCONFIG)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]

    tensors = []
    for prefix, module, ema_prefix, suffix in (
        ("enc", enc, "model_ema.encoder", "encoder."),
        ("dec", dec, "model_ema.decoder", "decoder."),
    ):
        for name, _ in module.state_dict().items():
            key = ema_prefix + name.replace(".", "")
            if key not in ck:
                raise SystemExit("missing EMA weight %s for %s.%s" % (key, prefix, name))
            arr = ck[key].detach().float().cpu().numpy()
            if name.endswith(".weight") and arr.ndim == 4:
                # conv kernel [OC, IC, KH, KW] -> GGUF F16.  GGUF reverses the shape, so
                # ggml sees [KW, KH, IC, OC], which is what ggml_conv_2d expects.
                arr = arr.astype(np.float16)
            else:
                arr = arr.astype(np.float32)
            tname = prefix + "." + name
            tensors.append((tname, arr))
    del ck

    out = args.out
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    w = GGUFWriter(tmp, arch="jeveration_codec")
    w.add_architecture()
    w.add_string("jeveration_codec.kind", "openmagvit2")
    w.add_uint32("jeveration_codec.image_size", 512)
    w.add_uint32("jeveration_codec.grid_size", 512 // 16)
    w.add_uint32("jeveration_codec.channels", DDCONFIG["ch"])
    w.add_uint32("jeveration_codec.num_res_blocks", DDCONFIG["num_res_blocks"])
    w.add_uint32("jeveration_codec.z_channels", DDCONFIG["z_channels"])
    w.add_uint32("jeveration_codec.codebook_dim", 18)
    w.add_uint32("jeveration_codec.codebook_size", 1 << 18)
    w.add_uint32("jeveration_codec.tokens", (512 // 16) ** 2)
    w.add_string("jeveration_codec.ch_mult", ",".join(str(v) for v in DDCONFIG["ch_mult"]))
    for name, arr in tensors:
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    os.replace(tmp, out)

    n_f16 = sum(1 for _, a in tensors if a.dtype == np.float16)
    print("wrote %s (%d tensors, %d F16 conv, %.1f MiB)" %
          (out, len(tensors), n_f16, os.path.getsize(out) / 1048576.0))


if __name__ == "__main__":
    main()
