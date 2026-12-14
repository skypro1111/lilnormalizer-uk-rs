"""Stage-by-stage parity of the Rust engine against the PyTorch reference.

Runs `lilnorm-cli --trace` on probe sentences and compares token ids, encoder states, CRF
emissions and tags, span bounds, span features, class/attribute distributions, the decoder
prefix and memory, first-step logits, greedy tokens and the final string; then whole-text
output on long multi-window inputs. Use the FP32 export (the INT8 one differs by design).

  cargo build --release
  python3 scripts/parity_check.py --model lilnormalizer-uk.fp32.safetensors
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from lilnormalizer import taxonomy as tx
from lilnormalizer.infer import Normalizer, greedy_decode
from lilnormalizer.windowing import MAX_LEN

BIN = Path(__file__).resolve().parents[1] / "target/release/lilnorm-cli"

PROBES = [
    "https://github.com/lang-uk/ukrainian-tts-preprocessing", "http://localhost:8080/api/v2/health?timeout=30&retry=3",
    "docker.io/library/postgres:16.4-alpine", "192.168.0.1/24", "127.0.0.1:8095", "ivan.petrenko+work@mail.gov.ua",
    "У 2020–2025 рр. до 350-річчя міста збудували 3-поверховий корпус.", "Напруга 220 В / 50 Гц, опір 47 Ом.",
    "Купили 2 1/4 кг борошна та 1 3/4 л молока.", "Зйомка на 50 мм f/1.8 з витримкою 1/250 с.",
    "Гол забили на 90+3-й хв матчу.", "Двигун 2.0 TDI витрачає 5,4 л/100 км.", "Чекайте 10 - 15 хвилин, будь ласка.",
    "Повідомляють про рух 3 груп БпЛА біля Житомира.", "Чергують 2 бригади, а 3 бригада — у резерві.",
    "Опитування охопило 5 мешканців.", "Аналітики нагадали, що показник WACC для галузі лишається високим.",
    "Проєкт Suppose Dough Hannah стартує восени.", "У нас стоїть Unknown 14, а код написано на typescript.",
    "Документація лежить на adventure.net, а у коментарі написано lie.",
    "Замовляй на doing.io, сайт alright.net уже працює.", "Він купив 2 ножиць, 3 окулярів і 4 дверей.",
    "Тариф 6,85 грн/кВт·год, площа 86,4/52,1/14,8 м², ціна $1 678/м².",
    "Графік: пн–пт 08:30–19:00, тел. (044) 234-56-78, USSD *111#.",
    "АТ 135/85 мм рт. ст., ЧСС 68 уд/хв, розчин H₂SO₄ 10% і NaCl 0,9%.",
    "Модель 12,7M параметрів працює на 64 ГБ DDR5-6000 і 2 ТБ NVMe SSD.",
    "Ми використовуємо PyTorch, HuggingFace, kubectl, nginx, PostgreSQL та GraphQL.",
    "Чисте українське речення без цифр і латиниці має лишитися без змін.",
]

LONG = [
    ("Зустріч призначено на 12.03.2025 о 10:30. " * 12).strip(),
    "Температура " + ", ".join(f"{i} °C" for i in range(1, 70)) + ".",
    ("У 2020–2025 рр. до 350-річчя міста збудували 3-поверховий корпус! Ціна $1 678/м²… "
     "Тел. (044) 234-56-78? Так. ") * 5,
    "Рядок без розділових знаків " + " ".join(str(i * 37) for i in range(80)),
]


def maxdiff(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        return float("inf")
    return float(np.abs(a - b).max()) if a.size else 0.0


def torch_trace(nz: Normalizer, text: str) -> dict:
    m, v = nz.model, nz.vocab
    chunk = text[:MAX_LEN] if len(text) > MAX_LEN else text
    ids, offs = v.encode(chunk)
    ids_t = torch.tensor([ids])
    mask = torch.ones_like(ids_t, dtype=torch.bool)
    with torch.no_grad():
        h, em = m.encode(ids_t, mask)
        tags = m.part1.crf.viterbi(em.float(), mask)[0]
        out = {"ids": ids, "hidden": h[0].numpy(), "emissions": em[0].numpy(), "tags": tags, "spans": []}
        for ts, te in tx.spans_from_tags(tags):
            sb, ss, se = torch.tensor([0]), torch.tensor([ts]), torch.tensor([te])
            feats = m.part1.pooler(h, mask, sb, ss, se)
            cls_logits, z, attr = m.span_heads(h, mask, sb, ss, se)
            cls_p = cls_logits.float().softmax(-1)
            dists = [a.float().softmax(-1) for a in attr]
            prefix = m.conditioning(cls_p, z, dists)
            mem, mm = m.part3.memory(h, mask, sb, ss, se)
            first, _ = m.part3.start(prefix, mem, mm)
            ml = torch.clamp(16 * (se - ss) + 32, max=nz.max_decode)
            toks = greedy_decode(m.part3, prefix, mem, mm, ml)[0]
            out["spans"].append({"ts": ts, "te": te, "feats": feats[0].numpy(), "cls_p": cls_p[0].numpy(),
                                 "dists": torch.cat(dists, -1)[0].numpy(), "prefix": prefix[0].numpy(),
                                 "mem": mem[0][mm[0]].numpy(), "first_logits": first[0].numpy(),
                                 "tokens": toks})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="best.pt (default: download from the HF model repo)")
    ap.add_argument("--model", default="lilnormalizer-uk.fp32.safetensors")
    ap.add_argument("--tol", type=float, default=2e-3, help="max abs diff allowed per stage (fp32)")
    a = ap.parse_args()
    sents = list(PROBES) + [
        "Рівень CO2 в спальні сягнув 1420 ppm.", "🔥🔥 Знижка 50% до 20:00!", "Під'їзд В, квартири 40-60.",
        "Відкрий C:\\Program Files\\, режим адмін/користувач.", "Ω ≈ 3,5 кОм ± 2 %", "",
        "Емодзі 🧑🏽‍💻 і символ ⚡ та ℃", "a", "1",
    ]
    if a.ckpt is None:
        from huggingface_hub import hf_hub_download
        a.ckpt = hf_hub_download("skypro1111/lilnormalizer-uk", "pytorch/best.pt")
    nz = Normalizer.from_checkpoint(a.ckpt)
    worst: dict[str, float] = {}
    bad = 0
    for s in sents:
        r = json.loads(subprocess.run([BIN, "-m", a.model, "--trace", s], capture_output=True, text=True,
                                      check=True).stdout)
        want = nz.normalize(s)
        if r["out"] != want:
            bad += 1
            print(f"OUT MISMATCH: {s!r}\n  rust : {r['out']!r}\n  torch: {want!r}")
        if not s:
            continue
        t = torch_trace(nz, s)
        checks = {"ids": r["ids"] == t["ids"], "tags": r["tags"] == t["tags"],
                  "n_spans": len(r["trace_spans"]) == len(t["spans"])}
        diffs = {"hidden": maxdiff(r["hidden"], t["hidden"]), "emissions": maxdiff(r["emissions"], t["emissions"])}
        for rs, ts in zip(r["trace_spans"], t["spans"]):
            checks["span_bounds"] = checks.get("span_bounds", True) and (rs["ts"], rs["te"]) == (ts["ts"], ts["te"])
            checks["tokens"] = checks.get("tokens", True) and rs["tokens"] == ts["tokens"]
            for k in ("feats", "cls_p", "dists", "prefix", "mem", "first_logits"):
                diffs[k] = max(diffs.get(k, 0.0), maxdiff(rs[k], ts[k]))
        for k, v in diffs.items():
            worst[k] = max(worst.get(k, 0.0), v)
        failed = [k for k, ok in checks.items() if not ok] + [k for k, v in diffs.items() if v > a.tol]
        if failed:
            bad += 1
            print(f"STAGE MISMATCH {failed}: {s!r}  diffs={ {k: f'{v:.2e}' for k, v in diffs.items()} }")
    for s in LONG:
        out = subprocess.run([BIN, "-m", a.model, s], capture_output=True, text=True, check=True).stdout.rstrip("\n")
        want = nz.normalize(s)
        if out != want:
            bad += 1
            print(f"LONG MISMATCH (len {len(s)}):\n  rust : {out[:300]!r}\n  torch: {want[:300]!r}")
    print(f"{len(sents)} sentences + {len(LONG)} long texts, {bad} mismatches")
    print("worst abs diff per stage:", {k: f"{v:.2e}" for k, v in worst.items()})
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
