use lilnormalizer::ops::{linear_batch, WeightMatrix};
use std::time::Instant;
fn main() {
    let (rows, cols) = (1024usize, 256usize);
    let data: Vec<i8> = (0..rows * cols).map(|i| ((i * 7919) % 255) as i8).collect();
    let w = WeightMatrix::Q8Row { rows, cols, scales: vec![0.01; rows], data };
    let wf = WeightMatrix::F32 { rows, cols, data: (0..rows * cols).map(|i| (i % 13) as f32 * 0.1).collect() };
    for &n in &[1usize, 4, 40] {
        let x: Vec<f32> = (0..n * cols).map(|i| ((i % 17) as f32 - 8.0) * 0.3).collect();
        let mut out = vec![0f32; n * rows];
        for (name, m) in [("q8", &w), ("f32", &wf)] {
            let reps = 2000 / n.max(1) + 50;
            let t = Instant::now();
            for _ in 0..reps { linear_batch(m, None, &x, n, &mut out); }
            let s = t.elapsed().as_secs_f64();
            println!("{name} n={n:3}: {:7.2} us/call  {:6.1} GMAC/s", s / reps as f64 * 1e6, (rows * cols * n * reps) as f64 / s / 1e9);
        }
    }
}
