// Eigen generic_fast_erf_float (rational approximation on [-4, 4]) vs f64 reference.
fn erf_fast(x: f32) -> f32 {
    let x = x.clamp(-4.0, 4.0);
    let x2 = x * x;
    let mut p = -2.726_142_3e-10f32;
    p = p.mul_add(x2, 2.770_681_4e-08);
    p = p.mul_add(x2, -2.101_024e-06);
    p = p.mul_add(x2, -5.692_506_4e-05);
    p = p.mul_add(x2, -7.349_906_3e-04);
    p = p.mul_add(x2, -2.954_600e-03);
    p = p.mul_add(x2, -1.609_603_3e-02);
    p *= x;
    let mut q = -1.456_607_2e-05f32;
    q = q.mul_add(x2, -2.133_740_6e-04);
    q = q.mul_add(x2, -1.682_827e-03);
    q = q.mul_add(x2, -7.373_329e-03);
    q = q.mul_add(x2, -1.426_474e-02);
    p / q
}
fn erf_ref(x: f64) -> f64 { // series / continued fraction via high-precision erfc (Chebyshev, NR erfc refined)
    // use libm-quality: integrate with series for |x|<3, asymptotic otherwise
    if x.abs() < 3.0 {
        let mut sum = x; let mut term = x; let x2 = x * x;
        for n in 1..200 { term *= -x2 / n as f64; let t = term / (2 * n + 1) as f64; sum += t; if t.abs() < 1e-17 { break; } }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else { x.signum() * (1.0 - (-(x * x)).exp() / (x.abs() * std::f64::consts::PI.sqrt()) * (1.0 - 0.5 / (x * x) + 0.75 / (x * x * x * x))) }
}
fn main() {
    let (mut worst, mut wx) = (0f64, 0f32);
    let mut wg = 0f64;
    for i in -800000..=800000 {
        let x = i as f32 / 100000.0;
        let e = (erf_fast(x) as f64 - erf_ref(x as f64)).abs();
        if e > worst { worst = e; wx = x; }
        let g = 0.5 * x as f64 * (1.0 + erf_fast(x * std::f32::consts::FRAC_1_SQRT_2) as f64);
        let gr = 0.5 * x as f64 * (1.0 + erf_ref(x as f64 / 2f64.sqrt()));
        wg = wg.max((g - gr).abs());
    }
    println!("max |erf_fast - erf| = {worst:.3e} at x={wx}; max |gelu_fast - gelu| = {wg:.3e} on [-8, 8]");
}
