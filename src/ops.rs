//! Math kernels. The W8A8 path (per-row INT8 weights x per-token INT8 activations, i32 accumulate)
//! is the one of stressor/rust/src/ops.rs; safe Rust that LLVM vectorizes (NEON sdot / AVX2).

/// A [rows, cols] weight matrix in nn.Linear layout (out x in).
pub enum WeightMatrix {
    Q8Row { rows: usize, cols: usize, scales: Vec<f32>, data: Vec<i8> },
    F32 { rows: usize, cols: usize, data: Vec<f32> },
}

impl WeightMatrix {
    pub fn rows(&self) -> usize {
        match self {
            WeightMatrix::Q8Row { rows, .. } | WeightMatrix::F32 { rows, .. } => *rows,
        }
    }
    pub fn cols(&self) -> usize {
        match self {
            WeightMatrix::Q8Row { cols, .. } | WeightMatrix::F32 { cols, .. } => *cols,
        }
    }
    /// out = row `r` (dequantized) — embedding lookup.
    pub fn copy_row(&self, r: usize, out: &mut [f32]) {
        match self {
            WeightMatrix::F32 { cols, data, .. } => out.copy_from_slice(&data[r * cols..(r + 1) * cols]),
            WeightMatrix::Q8Row { cols, scales, data, .. } => {
                let s = scales[r];
                for (o, &q) in out.iter_mut().zip(&data[r * cols..(r + 1) * cols]) {
                    *o = q as f32 * s;
                }
            }
        }
    }
}

/// Exact GELU (`approximate='none'`): 0.5 x (1 + erf(x / sqrt 2)).
#[inline]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// erf in f32: Eigen's rational approximation on [-4, 4] (generic_fast_erf_float), branch-free so
/// it vectorizes; max abs error 4.5e-7 vs exact erf, GELU within 1.1e-6 abs (examples/erfcheck.rs).
#[inline]
fn erf(x: f32) -> f32 {
    let x = x.clamp(-4.0, 4.0);
    let x2 = x * x;
    let mut p = -2.726_142_3e-10f32;
    p = p.mul_add(x2, 2.770_681_4e-08);
    p = p.mul_add(x2, -2.101_024e-06);
    p = p.mul_add(x2, -5.692_506_4e-05);
    p = p.mul_add(x2, -7.349_906_3e-04);
    p = p.mul_add(x2, -2.954_600e-03);
    p = p.mul_add(x2, -1.609_603_3e-02);
    let mut q = -1.456_607_2e-05f32;
    q = q.mul_add(x2, -2.133_740_6e-04);
    q = q.mul_add(x2, -1.682_827e-03);
    q = q.mul_add(x2, -7.373_329e-03);
    q = q.mul_add(x2, -1.426_474e-02);
    x * p / q
}

/// LayerNorm over one vector (eps 1e-5, as nn.LayerNorm).
#[inline]
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// LayerNorm applied row by row to `[n, d]`.
pub fn layer_norm_rows(x: &[f32], d: usize, w: &[f32], b: &[f32], out: &mut [f32]) {
    for (xi, oi) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        layer_norm(xi, w, b, oi);
    }
}

/// exp in f32 (Cephes expf: x = n ln2 + r, degree-6 polynomial for e^r, scale by 2^n via the
/// exponent bits); branch-free so it vectorizes, ~1 ulp on [-87, 88]; below that it returns ~0.
#[inline]
pub fn fast_exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E).round();
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let mut p = 1.987_569_1e-4f32;
    p = p.mul_add(r, 1.398_199_9e-3);
    p = p.mul_add(r, 8.333_452e-3);
    p = p.mul_add(r, 4.166_579_6e-2);
    p = p.mul_add(r, 1.666_666_5e-1);
    p = p.mul_add(r, 5.000_000_1e-1);
    let y = (p * r).mul_add(r, r) + 1.0;
    y * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

#[inline]
pub fn softmax_in_place(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for v in x.iter_mut() {
        *v = fast_exp(*v - m);
        s += *v;
    }
    let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Index of the first maximum (numpy / torch argmax tie rule).
#[inline]
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

/// f32 dot product: 16 independent fused multiply-add lanes (vectorizes to NEON fmla / AVX2 vfmadd).
#[inline]
pub fn dot_f32(w: &[f32], x: &[f32]) -> f32 {
    let mut a = [0.0f32; 16];
    let mut wc = w.chunks_exact(16);
    let mut xc = x.chunks_exact(16);
    for (w16, x16) in (&mut wc).zip(&mut xc) {
        for i in 0..16 {
            a[i] = w16[i].mul_add(x16[i], a[i]);
        }
    }
    let mut r = 0.0f32;
    for v in a {
        r += v;
    }
    for (&wi, &xi) in wc.remainder().iter().zip(xc.remainder()) {
        r = wi.mul_add(xi, r);
    }
    r
}

#[inline]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = 0i32;
    let mut ac = a.chunks_exact(16);
    let mut bc = b.chunks_exact(16);
    for (a16, b16) in (&mut ac).zip(&mut bc) {
        let mut s = 0i32;
        for i in 0..16 {
            s += (a16[i] as i32) * (b16[i] as i32);
        }
        acc += s;
    }
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder()) {
        acc += (x as i32) * (y as i32);
    }
    acc
}

/// Four weight rows against one token row (token row read once; 4 independent accumulators).
#[inline]
fn dot_i8_4x1(w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8], x: &[i8]) -> [i32; 4] {
    let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
    for i in 0..x.len() {
        let xv = x[i] as i32;
        s0 += (w0[i] as i32) * xv;
        s1 += (w1[i] as i32) * xv;
        s2 += (w2[i] as i32) * xv;
        s3 += (w3[i] as i32) * xv;
    }
    [s0, s1, s2, s3]
}

/// acc[r] = W[r] · x for all rows (4 rows per pass).
fn gemv_i8(w: &[i8], c: usize, x: &[i8], acc: &mut [i32]) {
    let rows = acc.len();
    let r4 = rows / 4 * 4;
    let mut r = 0;
    while r < r4 {
        let d4 = dot_i8_4x1(&w[r * c..(r + 1) * c], &w[(r + 1) * c..(r + 2) * c],
                            &w[(r + 2) * c..(r + 3) * c], &w[(r + 3) * c..(r + 4) * c], x);
        acc[r..r + 4].copy_from_slice(&d4);
        r += 4;
    }
    while r < rows {
        acc[r] = dot_i8(&w[r * c..(r + 1) * c], x);
        r += 1;
    }
}

/// One weight row against 4 token rows (weight row read once).
#[inline]
fn dot_i8_1x4(w: &[i8], x0: &[i8], x1: &[i8], x2: &[i8], x3: &[i8]) -> [i32; 4] {
    let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
    for i in 0..w.len() {
        let wv = w[i] as i32;
        s0 += wv * (x0[i] as i32);
        s1 += wv * (x1[i] as i32);
        s2 += wv * (x2[i] as i32);
        s3 += wv * (x3[i] as i32);
    }
    [s0, s1, s2, s3]
}

/// Symmetric per-token INT8 activations: q = round(x * 127 / max|x|).
fn quantize_activations(x: &[f32], n: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    let mut xq = vec![0i8; n * cols];
    let mut sc = vec![0.0f32; n];
    for t in 0..n {
        let row = &x[t * cols..(t + 1) * cols];
        let m = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        if m > 0.0 {
            sc[t] = m / 127.0;
            let inv = 127.0 / m;
            for (d, &v) in xq[t * cols..(t + 1) * cols].iter_mut().zip(row) {
                *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (xq, sc)
}

/// out[n, rows] = x[n, cols] · Wᵀ + bias.
pub fn linear_batch(mat: &WeightMatrix, bias: Option<&[f32]>, x: &[f32], n: usize, out: &mut [f32]) {
    if n == 0 {
        return;
    }
    match mat {
        WeightMatrix::Q8Row { rows, cols, scales, data } => {
            let (r_len, c) = (*rows, *cols);
            let (xq, xs) = quantize_activations(x, n, c);
            if n < 4 {
                // GEMV: raw i32 dots 4 weight rows per pass, then one scale + bias pass
                let mut acc = vec![0i32; r_len];
                for t in 0..n {
                    let xt = &xq[t * c..(t + 1) * c];
                    gemv_i8(data, c, xt, &mut acc);
                    let o = &mut out[t * r_len..(t + 1) * r_len];
                    let xst = xs[t];
                    match bias {
                        Some(b) => {
                            for r in 0..r_len {
                                o[r] = acc[r] as f32 * (scales[r] * xst) + b[r];
                            }
                        }
                        None => {
                            for r in 0..r_len {
                                o[r] = acc[r] as f32 * (scales[r] * xst);
                            }
                        }
                    }
                }
                return;
            }
            let n4 = n / 4 * 4;
            for r in 0..r_len {
                let w = &data[r * c..(r + 1) * c];
                let ws = scales[r];
                let b = bias.map_or(0.0, |b| b[r]);
                let mut t = 0;
                while t < n4 {
                    let d4 = dot_i8_1x4(
                        w,
                        &xq[t * c..(t + 1) * c],
                        &xq[(t + 1) * c..(t + 2) * c],
                        &xq[(t + 2) * c..(t + 3) * c],
                        &xq[(t + 3) * c..(t + 4) * c],
                    );
                    for j in 0..4 {
                        out[(t + j) * r_len + r] = d4[j] as f32 * (ws * xs[t + j]) + b;
                    }
                    t += 4;
                }
                while t < n {
                    out[t * r_len + r] = dot_i8(w, &xq[t * c..(t + 1) * c]) as f32 * (ws * xs[t]) + b;
                    t += 1;
                }
            }
        }
        WeightMatrix::F32 { rows, cols, data } => {
            let (r_len, c) = (*rows, *cols);
            for r in 0..r_len {
                let w = &data[r * c..(r + 1) * c];
                let b = bias.map_or(0.0, |b| b[r]);
                for t in 0..n {
                    out[t * r_len + r] = dot_f32(w, &x[t * c..(t + 1) * c]) + b;
                }
            }
        }
    }
}
