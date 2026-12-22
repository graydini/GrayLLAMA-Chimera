#!/usr/bin/env python3
"""Fit a Jeveration hidden-width bridge between a backbone and the Qwen3.5-4B head.

The Jeveration image head expects 2560-wide hidden states.  A different backbone with
width D can use it through two linear maps:
  bridge.tail.weight  (D x 2560): Jeveration tail embedding -> backbone input space
  bridge.out.weight   (2560 x D): backbone final hidden state -> Jeveration head space

Collect final hidden states for the same prompts from the Qwen3.5-4B+LoRA backbone and
the target backbone with llama-server's /embeddings endpoint (--embeddings --pooling none),
then fit both maps with ridge regression and write a quantized GGUF bridge.

Usage:
  python conversion/jeveration_bridge.py collect --url http://host:port --out qwen.npz
  python conversion/jeveration_bridge.py collect --url http://host:port --out target.npz
  python conversion/jeveration_bridge.py fit --teacher qwen.npz --target target.npz \
      --out jeveration-bridge.gguf
"""
import argparse
import json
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
    flat = []
    lengths = []
    token_ids = []
    width = None
    for start in range(0, len(prompts), args.batch):
        batch = prompts[start:start + args.batch]
        res = _post_json(base + "/embeddings", {"input": batch, "pooling": "none"})
        if not isinstance(res, list) or len(res) != len(batch):
            raise SystemExit("unexpected /embeddings response")
        for prompt, item in zip(batch, res):
            emb = item["embedding"]
            tok = _post_json(base + "/tokenize", {"content": prompt, "add_special": False})
            ids = tok.get("tokens", [])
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
        print("collected %d/%d prompts" % (min(start + len(batch), len(prompts)), len(prompts)),
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(
        args.out,
        hidden=np.concatenate(flat, axis=0),
        lengths=np.asarray(lengths, dtype=np.int32),
        token_ids=np.asarray(token_ids, dtype=np.int32),
        width=np.asarray([width], dtype=np.int32),
        prompts=np.asarray(prompts),
    )
    total = sum(lengths)
    print("wrote %s: %d prompts, %d tokens, width %d" % (args.out, len(prompts), total, width))


def _fit_ridge(x, y, lam):
    """Fit y ~= x @ W.T + b with centered ridge regression, using normal equations."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    xm = x.mean(0, keepdim=True)
    ym = y.mean(0, keepdim=True)
    xc = x - xm
    yc = y - ym
    d = xc.shape[1]
    gram = xc.T @ xc
    scale = float(gram.diagonal().mean().clamp_min(1e-6))
    gram.diagonal().add_(lam * scale)
    w = torch.linalg.solve(gram, xc.T @ yc)  # [in, out]
    b = (ym - xm @ w).squeeze(0)
    return w.numpy().astype(np.float32), b.numpy().astype(np.float32)


def fit(args):
    import gguf
    from gguf import GGUFWriter, GGUFValueType
    from gguf.quants import quantize

    t = np.load(args.teacher, allow_pickle=True)
    g = np.load(args.target, allow_pickle=True)
    th, gh = t["hidden"], g["hidden"]
    tl, gl = t["lengths"], g["lengths"]
    if not np.array_equal(t["token_ids"], g["token_ids"]):
        raise SystemExit("teacher and target token_ids differ; use the same tokenizer or align rows")
    if not np.array_equal(tl, gl):
        raise SystemExit("teacher and target token lengths differ")
    th = th.astype(np.float32)
    gh = gh.astype(np.float32)
    hw, bw = int(t["width"][0]), int(g["width"][0])
    if th.shape[1] != hw or gh.shape[1] != bw:
        raise SystemExit("width metadata mismatch")
    if args.max_tokens and th.shape[0] > args.max_tokens:
        n_prompts = 0
        keep = 0
        for length in tl:
            if keep + int(length) > args.max_tokens:
                break
            keep += int(length)
            n_prompts += 1
        if n_prompts == 0:
            raise SystemExit("--max-tokens is smaller than the first prompt (%d tokens)" % int(tl[0]))
        th, gh = th[:keep], gh[:keep]
        tl, gl = tl[:n_prompts], gl[:n_prompts]
        print("using first %d tokens from %d prompts" % (keep, n_prompts), flush=True)
    print("fitting %d tokens: %d -> %d -> %d" % (th.shape[0], hw, bw, hw), flush=True)

    if args.val_fraction > 0:
        n_prompts = len(tl)
        rng = np.random.RandomState(0)
        order = rng.permutation(n_prompts)
        n_val = max(1, int(round(n_prompts * args.val_fraction)))
        val_prompts = set(int(i) for i in order[:n_val])
        starts = np.concatenate(([0], np.cumsum(tl)[:-1]))
        val_idx = np.concatenate([
            np.arange(starts[i], starts[i] + tl[i]) for i in val_prompts
        ])
        train_mask = np.ones(th.shape[0], dtype=bool)
        train_mask[val_idx] = False
        w_o, b_o = _fit_ridge(gh[train_mask], th[train_mask], args.ridge)
        w_t, b_t = _fit_ridge(th[train_mask], gh[train_mask], args.ridge)
        pred_o = gh[val_idx] @ w_o + b_o
        pred_t = th[val_idx] @ w_t + b_t
        cos = lambda a, b: float(np.mean(
            np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8)
        ))
        print("val tokens %d: out cos %.4f (teacher norm %.3f pred %.3f), tail cos %.4f" % (
            len(val_idx), cos(pred_o, th[val_idx]), float(np.linalg.norm(th[val_idx])),
            float(np.linalg.norm(pred_o)), cos(pred_t, gh[val_idx])), flush=True)

    out_w, out_b = _fit_ridge(gh, th, args.ridge)   # target hidden -> teacher hidden
    tail_w, tail_b = _fit_ridge(th, gh, args.ridge) # teacher hidden -> target hidden

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    meta = [
        ("jeveration_bridge.head_width", hw, GGUFValueType.UINT32),
        ("jeveration_bridge.backbone_width", bw, GGUFValueType.UINT32),
        ("jeveration_bridge.ridge", float(args.ridge), GGUFValueType.FLOAT32),
        ("jeveration_bridge.description", "ridge hidden-state stitch between backbones", GGUFValueType.STRING),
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

    add("bridge.tail.weight", tail_w.T, True)
    add("bridge.tail.bias", tail_b, False)
    add("bridge.out.weight", out_w.T, True)
    add("bridge.out.bias", out_b, False)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote %s (%.1f MiB)" % (args.out, os.path.getsize(args.out) / 1048576.0))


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
    f.add_argument("--ridge", type=float, default=1e-2)
    f.add_argument("--val-fraction", type=float, default=0.0)
    f.add_argument("--max-tokens", type=int, default=0)
    f.set_defaults(fn=fit)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
