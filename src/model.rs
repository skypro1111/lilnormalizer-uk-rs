//! The three-part normalizer (normalizer/src/model.py) and its greedy inference (infer.py).
//!
//! One window and one span at a time, unpadded: the attention masks of the batched PyTorch
//! code then reduce to "attend to every key that exists".

use std::path::Path;
use std::time::Instant;

use crate::ops::{argmax, dot_f32, gelu, layer_norm_rows, linear_batch, softmax_in_place, WeightMatrix};
use crate::st::SafeTensors;
use crate::text::{merge_spans, plan_windows, splice};
use crate::vocab::Vocab;

// ------------------------------------------------------------------ building blocks
struct Linear {
    w: WeightMatrix,
    b: Option<Vec<f32>>,
}

impl Linear {
    fn load(st: &SafeTensors, name: &str, out_f: usize, in_f: usize, bias: bool) -> Result<Self, String> {
        let w = st.matrix(&format!("{name}.weight"), out_f, in_f)?;
        let b = if bias { Some(st.f32(&format!("{name}.bias"), &[out_f])?) } else { None };
        Ok(Self { w, b })
    }
    fn out_f(&self) -> usize {
        self.w.rows()
    }
    /// x [n, in] -> [n, out]
    fn fwd(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * self.out_f()];
        linear_batch(&self.w, self.b.as_deref(), x, n, &mut out);
        out
    }
}

struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    fn load(st: &SafeTensors, name: &str, d: usize) -> Result<Self, String> {
        Ok(Self { w: st.f32(&format!("{name}.weight"), &[d])?, b: st.f32(&format!("{name}.bias"), &[d])? })
    }
    fn rows(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; x.len()];
        layer_norm_rows(x, self.w.len(), &self.w, &self.b, &mut out);
        out
    }
}

fn gelu_in_place(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu(*v);
    }
}

fn add_in_place(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += *b;
    }
}

/// RoPE tables (model.Rope): inv[i] = 1 / 10000^(2i/dh), angle = pos * inv[i].
struct Rope {
    half: usize,
    cos: Vec<f32>, // [max_pos, dh/2]
    sin: Vec<f32>,
}

impl Rope {
    fn new(dh: usize, max_pos: usize) -> Self {
        let half = dh / 2;
        let inv: Vec<f32> = (0..half).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / dh as f32)).collect();
        let mut cos = vec![0.0f32; max_pos * half];
        let mut sin = vec![0.0f32; max_pos * half];
        for p in 0..max_pos {
            for i in 0..half {
                let a = p as f32 * inv[i];
                cos[p * half + i] = a.cos();
                sin[p * half + i] = a.sin();
            }
        }
        Self { half, cos, sin }
    }
    /// Rotate interleaved pairs (x[2i], x[2i+1]) of one head vector at position `pos`.
    fn apply(&self, x: &mut [f32], pos: usize) {
        let c = &self.cos[pos * self.half..(pos + 1) * self.half];
        let s = &self.sin[pos * self.half..(pos + 1) * self.half];
        for i in 0..self.half {
            let (x1, x2) = (x[2 * i], x[2 * i + 1]);
            x[2 * i] = x1 * c[i] - x2 * s[i];
            x[2 * i + 1] = x1 * s[i] + x2 * c[i];
        }
    }
}

/// One attention head: softmax(q·Kᵀ/sqrt(dh))·V with K transposed: `kt[j * kt_stride + t]` is
/// dim j of key t (scores are axpy over keys, no horizontal sums); `v[t * dh + j]` row-major.
/// `p` is scratch for the attention weights.
#[allow(clippy::too_many_arguments)]
fn attend(q: &[f32], kt: &[f32], kt_stride: usize, n_k: usize, v: &[f32], dh: usize, out: &mut [f32], p: &mut Vec<f32>) {
    let scale = 1.0 / (dh as f32).sqrt();
    p.clear();
    p.resize(n_k, 0.0);
    for j in 0..dh {
        let qj = q[j] * scale;
        let row = &kt[j * kt_stride..j * kt_stride + n_k];
        for (pt, &k) in p.iter_mut().zip(row) {
            *pt = qj.mul_add(k, *pt);
        }
    }
    softmax_in_place(p);
    out.fill(0.0);
    for (t, &pt) in p.iter().enumerate() {
        for (o, &vv) in out.iter_mut().zip(&v[t * dh..(t + 1) * dh]) {
            *o = pt.mul_add(vv, *o);
        }
    }
}

/// Four queries of one head at once (each K row and V row read once for 4 queries).
/// `qs` holds the 4 query vectors [4 * dh]; results go to `out` [4 * dh].
#[allow(clippy::too_many_arguments)]
fn attend4(qs: &[f32], kt: &[f32], kt_stride: usize, n_k: usize, v: &[f32], dh: usize, out: &mut [f32], p: &mut [Vec<f32>; 4]) {
    let scale = 1.0 / (dh as f32).sqrt();
    for pi in p.iter_mut() {
        pi.clear();
        pi.resize(n_k, 0.0);
    }
    let [p0, p1, p2, p3] = p;
    for j in 0..dh {
        let (a, b, c, e) = (qs[j] * scale, qs[dh + j] * scale, qs[2 * dh + j] * scale, qs[3 * dh + j] * scale);
        let row = &kt[j * kt_stride..j * kt_stride + n_k];
        for ((((&k, x0), x1), x2), x3) in row.iter().zip(p0.iter_mut()).zip(p1.iter_mut()).zip(p2.iter_mut()).zip(p3.iter_mut()) {
            *x0 = a.mul_add(k, *x0);
            *x1 = b.mul_add(k, *x1);
            *x2 = c.mul_add(k, *x2);
            *x3 = e.mul_add(k, *x3);
        }
    }
    for pi in [&mut *p0, &mut *p1, &mut *p2, &mut *p3] {
        softmax_in_place(pi);
    }
    out.fill(0.0);
    let (o0, rest) = out.split_at_mut(dh);
    let (o1, rest) = rest.split_at_mut(dh);
    let (o2, o3) = rest.split_at_mut(dh);
    for t in 0..n_k {
        let vr = &v[t * dh..(t + 1) * dh];
        let (w0, w1, w2, w3) = (p0[t], p1[t], p2[t], p3[t]);
        for j in 0..dh {
            o0[j] = w0.mul_add(vr[j], o0[j]);
            o1[j] = w1.mul_add(vr[j], o1[j]);
            o2[j] = w2.mul_add(vr[j], o2[j]);
            o3[j] = w3.mul_add(vr[j], o3[j]);
        }
    }
}

/// Split [n, stride] rows holding (k | v) of all heads at offsets (koff, voff) into per-head
/// transposed keys [h][dh][n] and row-major values [h][n][dh].
fn split_heads(x: &[f32], n: usize, stride: usize, koff: usize, voff: usize, h: usize, dh: usize) -> (Vec<f32>, Vec<f32>) {
    let mut kt = vec![0.0f32; h * dh * n];
    let mut v = vec![0.0f32; h * n * dh];
    for t in 0..n {
        let row = &x[t * stride..(t + 1) * stride];
        for hd in 0..h {
            for j in 0..dh {
                kt[hd * dh * n + j * n + t] = row[koff + hd * dh + j];
            }
            v[hd * n * dh + t * dh..hd * n * dh + (t + 1) * dh].copy_from_slice(&row[voff + hd * dh..voff + (hd + 1) * dh]);
        }
    }
    (kt, v)
}

struct FeedForward {
    l0: Linear,
    l3: Linear,
}

impl FeedForward {
    fn load(st: &SafeTensors, p: &str, d: usize, ff: usize) -> Result<Self, String> {
        Ok(Self { l0: Linear::load(st, &format!("{p}.0"), ff, d, true)?, l3: Linear::load(st, &format!("{p}.3"), d, ff, true)? })
    }
    fn fwd(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut h = self.l0.fwd(x, n);
        gelu_in_place(&mut h);
        self.l3.fwd(&h, n)
    }
}

// --------------------------------------------------------------------------- Part 1
struct EncoderLayer {
    ln1: LayerNorm,
    qkv: Linear,
    o: Linear,
    ln2: LayerNorm,
    ff: FeedForward,
}

struct Part1 {
    emb: WeightMatrix,
    convs: Vec<(usize, Vec<f32>, Vec<f32>)>, // (k, weight [d*k], bias [d])
    stem_proj: Linear,
    layers: Vec<EncoderLayer>,
    ln: LayerNorm,
    tag_head: Linear,
    pool_w: Vec<f32>,
    pool_b: f32,
    cls0: Linear,
    cls3: Linear,
    trans: Vec<f32>, // [5, 5] masked
    start: Vec<f32>,
    end: Vec<f32>,
}

// --------------------------------------------------------------------------- Part 2
struct Part2 {
    mlp0: Linear,
    mlp3: Linear,
    mlp4: LayerNorm,
    heads: Vec<Linear>,
    form_dist: Linear,
    form_hid: Linear,
    form_out1: Linear,
    form_out2: LayerNorm,
}

// --------------------------------------------------------------------------- Part 3
struct DecoderLayer {
    ln1: LayerNorm,
    qkv: Linear,
    o: Linear,
    ln2: LayerNorm,
    cq: Linear,
    ckv: Linear,
    co: Linear,
    ln3: LayerNorm,
    ff: FeedForward,
}

struct Part3 {
    tok: WeightMatrix, // [V, d]: token embedding and (tied) output projection
    class_emb: Linear, // n_classes -> d, no bias
    in_span: Vec<f32>,
    rel_start: Vec<f32>,
    rel_end: Vec<f32>,
    ctx_dist: Vec<f32>,
    mem_ln: LayerNorm,
    layers: Vec<DecoderLayer>,
    ln: LayerNorm,
}

/// One normalized span: [start, end) in characters of the input and its verbalization.
#[derive(Debug, Clone)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub norm: String,
    pub class: usize,
}

/// Intermediate tensors of the first window (for parity tests against PyTorch).
/// Wall time per stage (seconds) and work counters, summed over calls.
#[derive(Default, Clone, Debug)]
pub struct Prof {
    pub encode: f64,
    pub viterbi: f64,
    pub heads: f64,
    pub memory: f64,
    pub decode: f64,
    pub total: f64,
    pub tokens: usize,
    pub spans: usize,
    pub steps: usize,
}

impl Prof {
    pub fn add(&mut self, o: &Prof) {
        self.encode += o.encode;
        self.viterbi += o.viterbi;
        self.heads += o.heads;
        self.memory += o.memory;
        self.decode += o.decode;
        self.total += o.total;
        self.tokens += o.tokens;
        self.spans += o.spans;
        self.steps += o.steps;
    }
}

#[derive(Default)]
pub struct Trace {
    pub prof: Prof,
    pub ids: Vec<u32>,
    pub hidden: Vec<f32>,
    pub emissions: Vec<f32>,
    pub tags: Vec<usize>,
    pub spans: Vec<TraceSpan>,
}

#[derive(Default)]
pub struct TraceSpan {
    pub ts: usize,
    pub te: usize,
    pub feats: Vec<f32>,
    pub cls_p: Vec<f32>,
    pub dists: Vec<f32>,
    pub prefix: Vec<f32>,
    pub mem: Vec<f32>,
    pub first_logits: Vec<f32>,
    pub tokens: Vec<u32>,
}

pub struct Normalizer {
    d: usize,
    heads: usize,
    ctx: usize,
    rel_max: usize,
    max_len: usize,
    overlap: usize,
    max_decode: usize,
    bos: u32,
    eos: u32,
    pub vocab: Vocab,
    rope: Rope,
    p1: Part1,
    p2: Part2,
    p3: Part3,
    pub quant: String,
}

impl Normalizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let st = SafeTensors::parse(bytes)?;
        let u = |k: &str| st.meta_usize(k);
        let (vsz, d, heads, ff) = (u("vocab_size")?, u("d")?, u("heads")?, u("ff")?);
        let (n_enc, n_dec, ctx, rel_max, n_cls) = (u("enc_layers")?, u("dec_layers")?, u("ctx")?, u("rel_max")?, u("n_classes")?);
        let attr_sizes = st.meta_list("attr_sizes")?;
        let kernels = st.meta_list("conv_kernels")?;
        let hid = u("part2_hidden")?;
        let n_attr: usize = attr_sizes.iter().sum();
        // Windows are cut in characters and each character is at most 4 byte-fallback tokens, so the
        // encoder needs 4 * max_len RoPE positions; the decoder needs max_decode + 4 (prefix + BOS).
        let (max_len, overlap, max_decode, max_pos) = (u("max_len")?, u("overlap")?, u("max_decode")?, u("max_pos")?);
        if heads == 0 || d % heads != 0 || (d / heads) % 2 != 0 {
            return Err(format!("bad metadata: d={d}, heads={heads}"));
        }
        if max_len == 0 || overlap >= max_len || max_pos < 4 * max_len || max_pos < max_decode + 4 {
            return Err(format!("bad metadata: max_len={max_len} overlap={overlap} max_decode={max_decode} max_pos={max_pos}"));
        }

        let cp = st.i32("vocab.codepoints", &[vsz - u("first_char")?])?;
        let vocab = Vocab::new(&cp, u("byte0")? as u32, u("first_char")? as u32, u("eos")? as u32)?;

        let mut convs = Vec::new();
        for (i, &k) in kernels.iter().enumerate() {
            convs.push((
                k,
                st.f32(&format!("part1.stem.convs.{i}.weight"), &[d, 1, k])?,
                st.f32(&format!("part1.stem.convs.{i}.bias"), &[d])?,
            ));
        }
        let mut enc = Vec::new();
        for i in 0..n_enc {
            let p = format!("part1.layers.{i}");
            enc.push(EncoderLayer {
                ln1: LayerNorm::load(&st, &format!("{p}.ln1"), d)?,
                qkv: Linear::load(&st, &format!("{p}.attn.qkv"), 3 * d, d, true)?,
                o: Linear::load(&st, &format!("{p}.attn.o"), d, d, true)?,
                ln2: LayerNorm::load(&st, &format!("{p}.ln2"), d)?,
                ff: FeedForward::load(&st, &format!("{p}.ff"), d, ff)?,
            });
        }
        let p1 = Part1 {
            emb: st.matrix("part1.emb.weight", vsz, d)?,
            convs,
            stem_proj: Linear::load(&st, "part1.stem.proj", d, d * kernels.len(), true)?,
            layers: enc,
            ln: LayerNorm::load(&st, "part1.ln", d)?,
            tag_head: Linear::load(&st, "part1.tag_head", 5, d, true)?,
            pool_w: st.f32("part1.pooler.score.weight", &[1, d])?,
            pool_b: st.f32("part1.pooler.score.bias", &[1])?[0],
            cls0: Linear::load(&st, "part1.cls_head.0", d, 5 * d, true)?,
            cls3: Linear::load(&st, "part1.cls_head.3", n_cls, d, true)?,
            trans: st.f32("crf.trans", &[5, 5])?,
            start: st.f32("crf.start", &[5])?,
            end: st.f32("crf.end", &[5])?,
        };
        let mut heads_v = Vec::new();
        for (i, &k) in attr_sizes.iter().enumerate() {
            heads_v.push(Linear::load(&st, &format!("part2.heads.{i}"), k, d, true)?);
        }
        let p2 = Part2 {
            mlp0: Linear::load(&st, "part2.mlp.0", hid, 5 * d, true)?,
            mlp3: Linear::load(&st, "part2.mlp.3", d, hid, true)?,
            mlp4: LayerNorm::load(&st, "part2.mlp.4", d)?,
            heads: heads_v,
            form_dist: Linear::load(&st, "part2.form_dist", d, n_attr, true)?,
            form_hid: Linear::load(&st, "part2.form_hid", d, d, true)?,
            form_out1: Linear::load(&st, "part2.form_out.1", d, d, true)?,
            form_out2: LayerNorm::load(&st, "part2.form_out.2", d)?,
        };
        let mut dec = Vec::new();
        for i in 0..n_dec {
            let p = format!("part3.layers.{i}");
            dec.push(DecoderLayer {
                ln1: LayerNorm::load(&st, &format!("{p}.ln1"), d)?,
                qkv: Linear::load(&st, &format!("{p}.self_attn.qkv"), 3 * d, d, true)?,
                o: Linear::load(&st, &format!("{p}.self_attn.o"), d, d, true)?,
                ln2: LayerNorm::load(&st, &format!("{p}.ln2"), d)?,
                cq: Linear::load(&st, &format!("{p}.cross.q"), d, d, true)?,
                ckv: Linear::load(&st, &format!("{p}.cross.kv"), 2 * d, d, true)?,
                co: Linear::load(&st, &format!("{p}.cross.o"), d, d, true)?,
                ln3: LayerNorm::load(&st, &format!("{p}.ln3"), d)?,
                ff: FeedForward::load(&st, &format!("{p}.ff"), d, ff)?,
            });
        }
        let p3 = Part3 {
            tok: st.matrix("part3.tok.weight", vsz, d)?,
            class_emb: Linear::load(&st, "part3.class_emb", d, n_cls, false)?,
            in_span: st.f32("part3.in_span.weight", &[2, d])?,
            rel_start: st.f32("part3.rel_start.weight", &[rel_max + 2, d])?,
            rel_end: st.f32("part3.rel_end.weight", &[rel_max + 2, d])?,
            ctx_dist: st.f32("part3.ctx_dist.weight", &[2 * ctx + 1, d])?,
            mem_ln: LayerNorm::load(&st, "part3.mem_ln", d)?,
            layers: dec,
            ln: LayerNorm::load(&st, "part3.ln", d)?,
        };
        Ok(Self {
            d,
            heads,
            ctx,
            rel_max,
            max_len,
            overlap,
            max_decode,
            bos: u("bos")? as u32,
            eos: u("eos")? as u32,
            vocab,
            rope: Rope::new(d / heads, max_pos),
            p1,
            p2,
            p3,
            quant: st.meta("quant").unwrap_or("?").to_string(),
        })
    }

    // ------------------------------------------------------------------ Part 1
    /// ids [T] -> (hidden [T, d], emissions [T, 5])
    fn encode(&self, ids: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let (d, t_len) = (self.d, ids.len());
        let mut x = vec![0.0f32; t_len * d];
        for (t, &id) in ids.iter().enumerate() {
            self.p1.emb.copy_row(id as usize, &mut x[t * d..(t + 1) * d]);
        }
        // conv stem: x + proj(gelu(cat_k depthwise_conv_k(x)))
        let kc = self.p1.convs.len();
        let mut cat = vec![0.0f32; t_len * kc * d];
        for (ki, (k, w, b)) in self.p1.convs.iter().enumerate() {
            let half = k / 2;
            for t in 0..t_len {
                let dst = &mut cat[t * kc * d + ki * d..t * kc * d + (ki + 1) * d];
                dst.copy_from_slice(b);
                for tap in 0..*k {
                    let src = t as isize + tap as isize - half as isize;
                    if src < 0 || src >= t_len as isize {
                        continue;
                    }
                    let xs = &x[src as usize * d..(src as usize + 1) * d];
                    for c in 0..d {
                        dst[c] += xs[c] * w[c * k + tap];
                    }
                }
            }
        }
        gelu_in_place(&mut cat);
        add_in_place(&mut x, &self.p1.stem_proj.fwd(&cat, t_len));

        let (h, dh) = (self.heads, d / self.heads);
        for layer in &self.p1.layers {
            let hn = layer.ln1.rows(&x);
            let mut qkv = layer.qkv.fwd(&hn, t_len); // [T, 3d] = [q | k | v]
            for t in 0..t_len {
                for hd in 0..h {
                    let o = t * 3 * d + hd * dh;
                    self.rope.apply(&mut qkv[o..o + dh], t);
                    self.rope.apply(&mut qkv[o + d..o + d + dh], t);
                }
            }
            let (kt, vh) = split_heads(&qkv, t_len, 3 * d, d, 2 * d, h, dh);
            let mut ctx = vec![0.0f32; t_len * d];
            let mut p = Vec::with_capacity(t_len);
            let mut p4: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(t_len));
            let (mut q4, mut o4) = (vec![0.0f32; 4 * dh], vec![0.0f32; 4 * dh]);
            for hd in 0..h {
                let (kth, vhh) = (&kt[hd * dh * t_len..(hd + 1) * dh * t_len], &vh[hd * t_len * dh..(hd + 1) * t_len * dh]);
                let t4 = t_len / 4 * 4;
                for t in (0..t4).step_by(4) {
                    for i in 0..4 {
                        let r = (t + i) * 3 * d + hd * dh;
                        q4[i * dh..(i + 1) * dh].copy_from_slice(&qkv[r..r + dh]);
                    }
                    attend4(&q4, kth, t_len, t_len, vhh, dh, &mut o4, &mut p4);
                    for i in 0..4 {
                        ctx[(t + i) * d + hd * dh..(t + i) * d + (hd + 1) * dh].copy_from_slice(&o4[i * dh..(i + 1) * dh]);
                    }
                }
                for t in t4..t_len {
                    attend(&qkv[t * 3 * d + hd * dh..t * 3 * d + (hd + 1) * dh], kth, t_len, t_len, vhh, dh,
                           &mut ctx[t * d + hd * dh..t * d + (hd + 1) * dh], &mut p);
                }
            }
            add_in_place(&mut x, &layer.o.fwd(&ctx, t_len));
            let hn2 = layer.ln2.rows(&x);
            add_in_place(&mut x, &layer.ff.fwd(&hn2, t_len));
        }
        let hid = self.p1.ln.rows(&x);
        let em = self.p1.tag_head.fwd(&hid, t_len);
        (hid, em)
    }

    /// Viterbi over masked CRF parameters; first maximum on ties.
    fn viterbi(&self, em: &[f32], t_len: usize) -> Vec<usize> {
        let n = 5;
        let (tr, st, en) = (&self.p1.trans, &self.p1.start, &self.p1.end);
        let mut score: Vec<f32> = (0..n).map(|j| st[j] + em[j]).collect();
        let mut bps: Vec<[usize; 5]> = Vec::with_capacity(t_len);
        for t in 1..t_len {
            let mut nxt = [0.0f32; 5];
            let mut bp = [0usize; 5];
            for to in 0..n {
                let mut best = 0;
                let mut bv = score[0] + tr[to];
                for fr in 1..n {
                    let v = score[fr] + tr[fr * n + to];
                    if v > bv {
                        bv = v;
                        best = fr;
                    }
                }
                nxt[to] = bv + em[t * n + to];
                bp[to] = best;
            }
            score.copy_from_slice(&nxt);
            bps.push(bp);
        }
        for j in 0..n {
            score[j] += en[j];
        }
        let mut tag = argmax(&score);
        let mut path = vec![tag];
        for t in (0..t_len.saturating_sub(1)).rev() {
            tag = bps[t][tag];
            path.push(tag);
        }
        path.reverse();
        path
    }

    // ------------------------------------------------------------- Parts 1-2 span heads
    /// SpanPooler features [h_s, h_e, attn_pool, mean_left, mean_right] (5d).
    fn pool(&self, h: &[f32], t_len: usize, ss: usize, se: usize) -> Vec<f32> {
        let d = self.d;
        let mut f = vec![0.0f32; 5 * d];
        f[..d].copy_from_slice(&h[ss * d..(ss + 1) * d]);
        f[d..2 * d].copy_from_slice(&h[(se - 1) * d..se * d]);
        let mut a: Vec<f32> = (ss..se).map(|l| dot_f32(&self.p1.pool_w, &h[l * d..(l + 1) * d]) + self.p1.pool_b).collect();
        softmax_in_place(&mut a);
        for (j, l) in (ss..se).enumerate() {
            for c in 0..d {
                f[2 * d + c] += a[j] * h[l * d + c];
            }
        }
        let mut mean = |lo: usize, hi: usize, off: usize| {
            for l in lo..hi {
                for c in 0..d {
                    f[off + c] += h[l * d + c];
                }
            }
            let cnt = (hi - lo).max(1) as f32;
            for c in 0..d {
                f[off + c] /= cnt;
            }
        };
        mean(ss.saturating_sub(self.ctx), ss, 3 * d);
        mean(se, (se + self.ctx).min(t_len), 4 * d);
        f
    }

    /// (class probs, concatenated attribute probs, prefix [2, d]) for one span.
    fn span_heads(&self, feats: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut c = self.p1.cls0.fwd(feats, 1);
        gelu_in_place(&mut c);
        let mut cls_p = self.p1.cls3.fwd(&c, 1);
        softmax_in_place(&mut cls_p);

        let mut z = self.p2.mlp0.fwd(feats, 1);
        gelu_in_place(&mut z);
        let z = self.p2.mlp4.rows(&self.p2.mlp3.fwd(&z, 1));
        let mut dists = Vec::new();
        for hd in &self.p2.heads {
            let mut p = hd.fwd(&z, 1);
            softmax_in_place(&mut p);
            dists.extend(p);
        }
        let mut f = self.p2.form_dist.fwd(&dists, 1);
        add_in_place(&mut f, &self.p2.form_hid.fwd(&z, 1));
        gelu_in_place(&mut f);
        let form = self.p2.form_out2.rows(&self.p2.form_out1.fwd(&f, 1));
        let mut prefix = self.p3.class_emb.fwd(&cls_p, 1);
        prefix.extend(form);
        (cls_p, dists, prefix)
    }

    // ------------------------------------------------------------------ Part 3
    /// Decoder memory for one span: window [max(0, s-ctx), min(T, e+ctx)) -> [W, d].
    fn memory(&self, h: &[f32], t_len: usize, ss: usize, se: usize) -> (Vec<f32>, usize) {
        let d = self.d;
        let (ws, we) = (ss.saturating_sub(self.ctx), (se + self.ctx).min(t_len));
        let w = we - ws;
        let mut m = vec![0.0f32; w * d];
        let pad = self.rel_max + 1;
        for (j, idx) in (ws..we).enumerate() {
            let ins = idx >= ss && idx < se;
            let rs = if ins { (idx - ss).min(self.rel_max) } else { pad };
            let re = if ins { (se - 1 - idx).min(self.rel_max) } else { pad };
            let cd = if idx < ss {
                (ss - idx).min(self.ctx)
            } else if idx >= se {
                (idx + 1 - se).min(self.ctx) + self.ctx
            } else {
                0
            };
            let row = &mut m[j * d..(j + 1) * d];
            let p3 = &self.p3;
            for c in 0..d {
                row[c] = h[idx * d + c]
                    + p3.in_span[ins as usize * d + c]
                    + p3.rel_start[rs * d + c]
                    + p3.rel_end[re * d + c]
                    + p3.ctx_dist[cd * d + c];
            }
        }
        (self.p3.mem_ln.rows(&m), w)
    }

    /// Greedy decode of one span. Returns (tokens, logits of the first char).
    fn decode(&self, prefix: &[f32], mem: &[f32], w: usize, max_len: usize) -> (Vec<u32>, Vec<f32>) {
        let (d, h, dh) = (self.d, self.heads, self.d / self.heads);
        let n_l = self.p3.layers.len();
        // cross-attention memory per layer: transposed keys [h][dh][W], values [h][W][dh]
        let cross: Vec<(Vec<f32>, Vec<f32>)> = self.p3.layers.iter()
            .map(|l| split_heads(&l.ckv.fwd(mem, w), w, 2 * d, 0, d, h, dh)).collect();
        // self-attention cache with fixed capacity: keys [h][dh][cap], values [h][cap][dh]
        let cap = max_len + 4;
        let mut kc: Vec<Vec<f32>> = vec![vec![0.0f32; h * dh * cap]; n_l];
        let mut vc: Vec<Vec<f32>> = vec![vec![0.0f32; h * cap * dh]; n_l];

        let step = |x_in: &[f32], pos: usize, kc: &mut Vec<Vec<f32>>, vc: &mut Vec<Vec<f32>>| -> Vec<f32> {
            let mut x = x_in.to_vec();
            let mut p = Vec::with_capacity(cap.max(w));
            for (li, l) in self.p3.layers.iter().enumerate() {
                let mut qkv = l.qkv.fwd(&l.ln1.rows(&x), 1);
                for hd in 0..h {
                    self.rope.apply(&mut qkv[hd * dh..(hd + 1) * dh], pos);
                    self.rope.apply(&mut qkv[d + hd * dh..d + (hd + 1) * dh], pos);
                }
                for hd in 0..h {
                    for j in 0..dh {
                        kc[li][hd * dh * cap + j * cap + pos] = qkv[d + hd * dh + j];
                    }
                    vc[li][hd * cap * dh + pos * dh..hd * cap * dh + (pos + 1) * dh]
                        .copy_from_slice(&qkv[2 * d + hd * dh..2 * d + (hd + 1) * dh]);
                }
                let mut ctx = vec![0.0f32; d];
                for hd in 0..h {
                    attend(&qkv[hd * dh..(hd + 1) * dh], &kc[li][hd * dh * cap..(hd + 1) * dh * cap], cap, pos + 1,
                           &vc[li][hd * cap * dh..(hd + 1) * cap * dh], dh, &mut ctx[hd * dh..(hd + 1) * dh], &mut p);
                }
                add_in_place(&mut x, &l.o.fwd(&ctx, 1));
                let q = l.cq.fwd(&l.ln2.rows(&x), 1);
                let (ckt, cv) = &cross[li];
                let mut cctx = vec![0.0f32; d];
                for hd in 0..h {
                    attend(&q[hd * dh..(hd + 1) * dh], &ckt[hd * dh * w..(hd + 1) * dh * w], w, w,
                           &cv[hd * w * dh..(hd + 1) * w * dh], dh, &mut cctx[hd * dh..(hd + 1) * dh], &mut p);
                }
                add_in_place(&mut x, &l.co.fwd(&cctx, 1));
                let f = l.ff.fwd(&l.ln3.rows(&x), 1);
                add_in_place(&mut x, &f);
            }
            let mut logits = vec![0.0f32; self.p3.tok.rows()];
            linear_batch(&self.p3.tok, None, &self.p3.ln.rows(&x), 1, &mut logits);
            logits
        };

        step(&prefix[..d], 0, &mut kc, &mut vc);
        step(&prefix[d..2 * d], 1, &mut kc, &mut vc);
        let mut e = vec![0.0f32; d];
        self.p3.tok.copy_row(self.bos as usize, &mut e);
        let mut logits = step(&e, 2, &mut kc, &mut vc);
        let first = logits.clone();
        let mut out = Vec::new();
        let mut pos = 3;
        for t in 0.. {
            let tk = if t >= max_len { self.eos } else { argmax(&logits) as u32 };
            if tk == self.eos {
                break;
            }
            out.push(tk);
            self.p3.tok.copy_row(tk as usize, &mut e);
            logits = step(&e, pos, &mut kc, &mut vc);
            pos += 1;
        }
        (out, first)
    }

    // ------------------------------------------------------------------ pipeline
    /// Normalize `text`; returns (output, kept spans in character offsets).
    pub fn analyze(&self, text: &str) -> (String, Vec<Span>) {
        let (out, spans, _) = self.run(text, false);
        (out, spans)
    }

    pub fn normalize(&self, text: &str) -> String {
        self.analyze(text).0
    }

    /// Like `analyze`, plus intermediate tensors of the first window.
    pub fn trace(&self, text: &str) -> (String, Vec<Span>, Trace) {
        self.run(text, true)
    }

    /// Stage timings of one call.
    pub fn profile(&self, text: &str) -> Prof {
        self.run(text, false).2.prof
    }

    fn run(&self, text: &str, want_trace: bool) -> (String, Vec<Span>, Trace) {
        let t_all = Instant::now();
        let chars: Vec<char> = text.chars().collect();
        let mut trace = Trace::default();
        let mut found: Vec<(usize, usize, String, usize)> = Vec::new();
        for (wi, win) in plan_windows(&chars, self.max_len, self.overlap).into_iter().enumerate() {
            let chunk = &chars[win.start..win.end];
            let (ids, offs) = self.vocab.encode(chunk);
            if ids.is_empty() {
                continue;
            }
            let t_len = ids.len();
            let t0 = Instant::now();
            let (h, em) = self.encode(&ids);
            let t1 = Instant::now();
            let tags = self.viterbi(&em, t_len);
            trace.prof.encode += (t1 - t0).as_secs_f64();
            trace.prof.viterbi += t1.elapsed().as_secs_f64();
            trace.prof.tokens += t_len;
            let tr = want_trace && wi == 0;
            if tr {
                trace.ids = ids.clone();
                trace.hidden = h.clone();
                trace.emissions = em.clone();
                trace.tags = tags.clone();
            }
            for (ts, te) in spans_from_tags(&tags) {
                let cs = offs[ts] + win.start;
                let ce = (offs[te - 1] + 1).min(chunk.len()) + win.start;
                if !(win.core_lo <= cs && cs < win.core_hi) {
                    continue;
                }
                let t0 = Instant::now();
                let feats = self.pool(&h, t_len, ts, te);
                let (cls_p, dists, prefix) = self.span_heads(&feats);
                let t1 = Instant::now();
                let (mem, w) = self.memory(&h, t_len, ts, te);
                let t2 = Instant::now();
                let max_len = (16 * (te - ts) + 32).min(self.max_decode);
                let (toks, first) = self.decode(&prefix, &mem, w, max_len);
                trace.prof.heads += (t1 - t0).as_secs_f64();
                trace.prof.memory += (t2 - t1).as_secs_f64();
                trace.prof.decode += t2.elapsed().as_secs_f64();
                trace.prof.spans += 1;
                trace.prof.steps += toks.len() + 1;
                if tr {
                    trace.spans.push(TraceSpan {
                        ts,
                        te,
                        feats: feats.clone(),
                        cls_p: cls_p.clone(),
                        dists,
                        prefix: prefix.clone(),
                        mem: mem.clone(),
                        first_logits: first,
                        tokens: toks.clone(),
                    });
                }
                found.push((cs, ce, self.vocab.decode(&toks), argmax(&cls_p)));
            }
        }
        let merged = merge_spans(found.iter().map(|(s, e, n, _)| (*s, *e, n.clone())).collect());
        let spans = merged
            .iter()
            .map(|(s, e, n)| Span {
                start: *s,
                end: *e,
                norm: n.clone(),
                class: found.iter().find(|f| f.0 == *s && f.1 == *e).map_or(0, |f| f.3),
            })
            .collect();
        trace.prof.total = t_all.elapsed().as_secs_f64();
        (splice(&chars, &merged), spans, trace)
    }
}

/// taxonomy.spans_from_tags over BIOES (O=0, B=1, I=2, E=3, S=4).
pub fn spans_from_tags(tags: &[usize]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (k, &t) in tags.iter().enumerate() {
        match t {
            4 => {
                spans.push((k, k + 1));
                start = None;
            }
            1 => start = Some(k),
            3 => {
                if let Some(s) = start {
                    spans.push((s, k + 1));
                    start = None;
                }
            }
            0 => start = None,
            _ => {}
        }
    }
    spans
}
