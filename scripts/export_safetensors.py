"""Export a lilnormalizer-uk PyTorch checkpoint to a .safetensors file for the Rust engine.

--quant q8  : W8A8 layout. Hidden-state Linear weights become per-row symmetric INT8
              (`name.q8` I8 [rows, cols] + `name.scale` F32 [rows]); embeddings, class/form
              tables, small heads and the CRF stay F32. Activations are quantized per token
              at run time by the engine.
--quant fp32: every tensor F32 (bit-for-bit reference for the Rust engine).

Needs the Python package (pip install "git+https://github.com/skypro1111/lilnormalizer-uk.git#egg=lilnormalizer-uk[pytorch]").
With no --ckpt the published checkpoint is downloaded from huggingface.co/skypro1111/lilnormalizer-uk.

  python3 scripts/export_safetensors.py --quant q8   --out lilnormalizer-uk.q8.safetensors
  python3 scripts/export_safetensors.py --quant fp32 --out lilnormalizer-uk.fp32.safetensors
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

from lilnormalizer.model import ModelConfig, TextNormalizer
from lilnormalizer.vocab import BOS, BYTE0, EOS, FIRST_CHAR, MASK, PAD, Vocab
from lilnormalizer.windowing import MAX_LEN, OVERLAP

MAX_DECODE = 320  # infer.Normalizer default

# Linear weights fed by hidden states (not by softmax vectors): quantized in --quant q8.
Q8_PATTERNS = [
    r"part1\.stem\.proj\.weight",
    r"part[13]\.layers\.\d+\.(attn|self_attn)\.(qkv|o)\.weight",
    r"part[13]\.layers\.\d+\.ff\.[03]\.weight",
    r"part3\.layers\.\d+\.cross\.(q|kv|o)\.weight",
    r"part1\.cls_head\.[03]\.weight",
    r"part2\.mlp\.[03]\.weight",
    r"part2\.form_hid\.weight",
    r"part2\.form_out\.1\.weight",
]
EMB_NAMES = ["part1.emb.weight", "part3.tok.weight"]  # q8 only with --q8-emb (tok is also the output projection)


def q8_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(w, dtype=np.float32)
    max_abs = np.abs(w).max(axis=1)
    scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
    inv = np.where(max_abs > 0, 127.0 / max_abs, 0.0).astype(np.float32)
    q = np.clip(np.rint(w * inv[:, None]), -127, 127).astype(np.int8)
    return q, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="best.pt (default: download pytorch/best.pt from the HF model repo)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", choices=["fp32", "q8"], default="q8")
    ap.add_argument("--q8-emb", action="store_true", help="also quantize the two embedding tables")
    ap.add_argument("--version", default="v10")
    a = ap.parse_args()

    if a.ckpt is None:
        from huggingface_hub import hf_hub_download
        a.ckpt = hf_hub_download("skypro1111/lilnormalizer-uk", "pytorch/best.pt")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**ck["config"])
    m = TextNormalizer(cfg)
    m.load_state_dict(ck["model"])
    m.eval()
    vocab = Vocab.from_dict(ck["vocab"])
    assert len(vocab) == cfg.vocab_size

    pats = [re.compile(p + r"$") for p in Q8_PATTERNS]
    q8_names = set()
    out: dict[str, np.ndarray] = {}
    for name, t in m.state_dict().items():
        if name == "part3.out.weight" or name.startswith("part1.crf."):
            continue
        arr = t.detach().float().numpy()
        quant = a.quant == "q8" and (any(p.match(name) for p in pats) or (a.q8_emb and name in EMB_NAMES))
        if quant:
            assert arr.ndim == 2, name
            q, s = q8_rows(arr)
            out[name + ".q8"], out[name + ".scale"] = q, s
            q8_names.add(name)
        else:
            out[name] = np.ascontiguousarray(arr, dtype=np.float32)
    with torch.no_grad():
        trans, start, end = m.part1.crf._params(torch.device("cpu"))
    out["crf.trans"] = trans.numpy().astype(np.float32)
    out["crf.start"] = start.numpy().astype(np.float32)
    out["crf.end"] = end.numpy().astype(np.float32)
    out["vocab.codepoints"] = np.asarray([ord(c) for c in vocab.chars], dtype=np.int32)

    meta = {
        "format": "lilnormalizer-safetensors-1",
        "version": a.version,
        "step": str(int(ck.get("step", 0))),
        "quant": a.quant + ("+emb" if a.q8_emb else ""),
        "vocab_size": str(cfg.vocab_size), "d": str(cfg.d), "heads": str(cfg.heads), "ff": str(cfg.ff),
        "enc_layers": str(cfg.enc_layers), "dec_layers": str(cfg.dec_layers), "ctx": str(cfg.ctx),
        "rel_max": str(cfg.rel_max), "n_classes": str(cfg.n_classes),
        "attr_sizes": ",".join(map(str, cfg.attr_sizes)), "part2_hidden": str(cfg.part2_hidden),
        "conv_kernels": ",".join(map(str, cfg.conv_kernels)), "max_pos": str(cfg.max_pos),
        "pad": str(PAD), "bos": str(BOS), "eos": str(EOS), "mask": str(MASK),
        "byte0": str(BYTE0), "first_char": str(FIRST_CHAR),
        "max_len": str(MAX_LEN), "overlap": str(OVERLAP), "max_decode": str(MAX_DECODE),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_file(out, a.out, metadata=meta)
    size = Path(a.out).stat().st_size
    n_q = sum(int(np.prod(out[n + ".q8"].shape)) for n in q8_names)
    n_all = sum(v.numel() for k, v in m.state_dict().items() if k != "part3.out.weight")
    print(f"wrote {a.out}: {size / 1e6:.2f} MB, {len(out)} tensors, q8 matrices {len(q8_names)} "
          f"({n_q / n_all:.1%} of {n_all} params)")


if __name__ == "__main__":
    main()
