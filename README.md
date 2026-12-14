# lilnormalizer-uk-rs

🌐 **English** · [Українська](README.uk.md)

**Pure safe Rust CPU inference for [lilnormalizer-uk](https://github.com/skypro1111/lilnormalizer-uk)**, the 12.69M-parameter neural Ukrainian TTS text normalizer. Zero dependencies, `#![forbid(unsafe_code)]`, no ONNX Runtime, no PyTorch. The model is one `.safetensors` file.

| | file | ms / sentence (1 thread, Apple M4) | val EM | test EM |
|---|---:|---:|---:|---:|
| **Rust INT8 (W8A8)** | **14.2 MB** | **6.3** | 83.24% | 83.36% |
| Rust FP32 | 50.8 MB | 22.1 | 83.26% | 83.40% |
| ONNX Runtime FP32 (reference) | 52.2 MB | 17.2 | 83.26% | 83.40% |

- The FP32 engine reproduces PyTorch / ONNX **exactly**: 0 differing outputs on 25,260 texts.
- INT8 is **3.6× smaller and 3.5× faster** than Rust FP32 (2.7× faster than ONNX Runtime FP32), at a cost of **−0.02 / −0.04 pp** exact match. See [INT8 regressions](#int8-regressions) below. Nothing is hidden there.
- Latency is the mean over 300 validation sentences (40 characters on average), one thread, after model load (~3 ms).

Related: [Python package + training code](https://github.com/skypro1111/lilnormalizer-uk) · [PyTorch / ONNX weights](https://huggingface.co/skypro1111/lilnormalizer-uk) · [browser demo](https://normalize.skravchenko.dev/)

---

## Quickstart

```bash
git clone https://github.com/skypro1111/lilnormalizer-uk-rs.git
cd lilnormalizer-uk-rs
cargo build --release          # stable Rust, no crates are downloaded

# weights: GitHub release v0.1.0
curl -LO https://github.com/skypro1111/lilnormalizer-uk-rs/releases/download/v0.1.0/lilnormalizer-uk.q8.safetensors

./target/release/lilnorm-cli -m lilnormalizer-uk.q8.safetensors \
  "Замовлення №2103-А на суму \$150,50 доставлять 12.05.2026 о 14:30."
# Замовлення номер дві тисячі сто три а на суму сто п'ятдесят доларів п'ятдесят центів
# доставлять дванадцятого травня дві тисячі двадцять шостого року о чотирнадцятій тридцять.
```

### CLI

```bash
lilnorm-cli -m MODEL "text"                              # one text -> stdout
lilnorm-cli -m MODEL --jsonl in.jsonl -o out.jsonl -j 8  # {"text": ...} per line -> {"out": ..., "spans": [[start, end, norm], ...]}
lilnorm-cli -m MODEL --bench in.jsonl --n 300 --profile  # 1-thread latency (mean / p50 / p95) + time per stage
lilnorm-cli -m MODEL --trace "text"                      # intermediate tensors as JSON (used by the parity check)
```

`--jsonl` hands texts to threads from a shared queue. On an M4 (4 performance + 6 efficiency cores) it does ~600 sentences/s with `-j 10`.

### Library

```rust
use lilnormalizer::Normalizer;

let nz = Normalizer::from_file("lilnormalizer-uk.q8.safetensors")?;   // or Normalizer::from_bytes(&bytes)
println!("{}", nz.normalize("Напруга 220 В / 50 Гц."));
let (out, spans) = nz.analyze("Опитування охопило 5 мешканців.");     // spans: start, end (char offsets), norm
```

`Normalizer` is `Send + Sync`: share one instance across threads. A runnable version is in `examples/basic.rs` (`cargo run --release --example basic -- MODEL`).

### Build flags

`.cargo/config.toml` builds with `-C target-cpu=native`. On Apple Silicon this enables `sdot`, which the INT8 path depends on. For a binary that runs on any CPU of the architecture:

```bash
RUSTFLAGS="-C target-cpu=generic" cargo build --release
```

On the M4 the generic build runs INT8 at 11.8 ms instead of 6.3, and FP32 at the same speed. Numbers on x86 and WebAssembly have not been measured yet.

---

## What the engine does

It is a line-by-line port of `lilnormalizer.infer.Normalizer` (greedy decoding):

1. Sliding windows: up to 320 characters, 64 characters of overlap, cut at sentence ends.
2. Encoding: character + UTF-8 byte-fallback vocabulary → conv stem → 6 RoPE encoder layers → BIOES emissions → CRF Viterbi.
3. Per span: pooled features → 28-class semiotic head + morphology planner → 2-token prefix.
4. Decoding: ±48-character memory window → 6-layer decoder with KV cache (greedy, `max_len = min(16·len + 32, 320)`).
5. Span merge across windows and right-to-left splice into the original text.

Source files:

- `src/model.rs`: the network.
- `src/ops.rs`: kernels.
- `src/st.rs`: safetensors reader.
- `src/text.rs`: windowing and splicing.
- `src/vocab.rs`: vocabulary.
- `src/json.rs`: JSON for the CLI.

### INT8 scheme (W8A8)

- **Weights:** 73 Linear matrices (96.6% of parameters) are stored as per-row symmetric INT8: `name.q8` (I8) + `name.scale` (F32 per output row).
- **Activations:** quantized per token (symmetric, max|x|/127) at run time. Dot products accumulate in `i32`, then are rescaled by `w_scale · x_scale`. With `target-cpu=native` on ARMv8.2+ LLVM compiles the inner loop to `sdot`.
- **Kept in F32:** both embedding tables (the decoder one is also the tied output projection), class/form tables, small heads, LayerNorm, the CRF. Quantizing the embeddings too saves only 0.9 MB, but the net loss on val/test grew from 4 to 18 sentences when we tried it.

### Speed work done so far

Profile on the M4 for the INT8 model: encoder 47%, decoder 52%. Linear layers are about 70% of the time, attention about 20%.

- 4-row × 1-token INT8 kernel for decoder steps: 17 → ~75 GMAC/s.
- FMA dot products.
- Branch-free f32 `erf` (GELU) and `exp` (softmax).
- Attention with transposed keys and a 4-query tile in the encoder.
- Fixed-capacity KV cache.

Not done yet: explicit NEON/`i8mm` (`smmla`) kernels (would need `unsafe`), threading within one sentence, x86/wasm tuning.

---

## Evaluation

All rows compare against ONNX Runtime FP32 on the same 25,260 texts:

- **val / test:** 10,646 / 10,664 sentences of the [published splits](https://huggingface.co/datasets/skypro1111/lilnormalizer-uk-dataset).
- **7 external benchmarks.**
- **156 probe sentences.**

Exact match (EM) is scored as in the main repo.

| | ONNX FP32 | Rust FP32 | Rust INT8 |
|---|---:|---:|---:|
| val EM | 83.26% | 83.26% | 83.24% |
| val EM, held-out English words | 67.44% | 67.44% | 67.36% |
| val span F1 | 0.99185 | 0.99185 | 0.99202 |
| test EM | 83.40% | 83.40% | 83.36% |
| test EM, held-out English words | 65.69% | 65.69% | 65.58% |
| test span F1 | 0.99227 | 0.99227 | 0.99219 |
| false positives, clean text (val / test) | 1/1000 · 0/965 | same | same |
| false positives, hard negatives (val / test) | 2/994 · 1/1010 | same | same |
| testset_big_v15 (tolerant / strict) | 89.8 / 83.1 | same | 89.8 / 83.1 |
| testset_domains_v2 | 93.4 / 92.4 | same | 93.4 / 92.4 |
| evalslice_translit_v2 | 90.3 | same | 90.3 |
| evalslice_agree2 | 90.5 | same | **88.9** (−1 of 63) |
| evalslice_v4 / feedback / feedback2 | 90.9 / 77.3 / 92.6 | same | same |
| outputs differing from ONNX FP32 | — | **0** of 25,260 | 73 of 25,260 |

### INT8 regressions

INT8 changes 64 of 21,310 val/test outputs compared to FP32:

- **24 broke:** correct in FP32, wrong in INT8.
- **17 fixed:** wrong in FP32, correct in INT8.
- **23 changed:** wrong in both.

Net: −7 sentences (−0.03%). Every val/test case is in [`eval/q8_vs_fp32_val_test.jsonl`](eval/q8_vs_fp32_val_test.jsonl).

- **21 of the 24 broken outputs are English transliteration, URLs and e-mails**, where FP32 is already balancing between two spellings: `pal → пел` (FP32 `пал`), `seal.io → шіл крапка айо`, `alleged → аледжд`, `genetically → дженетікалі`, `help@nominated.org → хелп ет…` (reference `гелп`).
- **3 are Ukrainian:**
  - `20:00` read as `до двадцятої` instead of `до двадцятої години`;
  - a Cyrillic hashtag `#цитатадня` became `Хештег Китатадня`;
  - casing of one sentence-initial word (`Дріб`) differs from the reference.
- **External benchmarks: 3 broke, 3 fixed.** Only evalslice_agree2 changes its score (−1 of 63).
  - Broke:
    - `Капітан вивів на лід 102 спортсменів` → `ста двох` (FP32 `сто двох`);
    - `сягнув 1 000 000 примірників` → `один мільйон` (FP32 `одного мільйона`);
    - `о 10:00` → `о десятій` (FP32 `о десятій годині`).
  - New case error in a sentence FP32 also gets wrong elsewhere: `зареєструвалися 4200 бігунів` → `чотирьох тисяч двохсот` (FP32 `чотири тисячі двісті`).

**Why outputs move at all:** activation rounding to INT8 shifts the logits slightly. That flips the greedy choice only where two continuations are nearly tied. The same effect means INT8 outputs can also differ slightly between CPUs and builds; FP32 is the bit-exact path.

**When to use which:** INT8 where download size and CPU time matter (edge, mobile, bulk CPU jobs). FP32 when you need outputs identical to the PyTorch/ONNX model.

---

## Exporting and verifying the weights yourself

```bash
pip install "git+https://github.com/skypro1111/lilnormalizer-uk.git#egg=lilnormalizer-uk[pytorch]" safetensors huggingface_hub
python3 scripts/export_safetensors.py --quant q8   --out lilnormalizer-uk.q8.safetensors     # pulls pytorch/best.pt from HF
python3 scripts/export_safetensors.py --quant fp32 --out lilnormalizer-uk.fp32.safetensors
cargo build --release && python3 scripts/parity_check.py --model lilnormalizer-uk.fp32.safetensors
# 37 sentences + 4 long texts, 0 mismatches
```

The parity check compares every stage with PyTorch: ids, encoder states, CRF tags, span features and distributions, decoder prefix and memory, first logits, greedy tokens, and the final string. The worst absolute difference in FP32 is 2.3e-5, on the emissions.

The release files hold the same tensors and metadata as this export of the v10 checkpoint (`pytorch/best.pt`, sha256 `bedd32a9…`); `SHA256SUMS` is attached to the release.

## License

- Code: MIT.
- Weights: Apache-2.0, same as the [model repo](https://huggingface.co/skypro1111/lilnormalizer-uk).
