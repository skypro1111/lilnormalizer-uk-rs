use lilnormalizer::ops::fast_exp;
fn main() {
    let mut worst = 0f64; let mut wx = 0f32;
    for i in -8700000..=8800000 { let x = i as f32 / 100000.0;
        let r = (x as f64).exp(); let e = ((fast_exp(x) as f64 - r) / r).abs(); if e > worst { worst = e; wx = x; } }
    println!("max rel err {worst:.3e} at {wx}  (f32 eps 1.19e-7)");
}
