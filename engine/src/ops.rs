//! CPU reference kernels. Row-major f32 everywhere.
//!
//! These are the semantics every other backend (WebGPU, native GPU) must match.

/// `c[m×n] = a[m×k] · b[k×n]` (+ `c` if `accumulate`), with arbitrary strides for a and b.
#[allow(clippy::too_many_arguments)]
pub fn gemm_strided(
    m: usize, k: usize, n: usize,
    a: &[f32], rsa: isize, csa: isize,
    b: &[f32], rsb: isize, csb: isize,
    c: &mut [f32], rsc: isize,
    accumulate: bool,
) {
    // Bounds checks: the furthest element each operand touches.
    let last = |r: usize, c: usize, rs: isize, cs: isize| {
        (r.saturating_sub(1) as isize * rs + c.saturating_sub(1) as isize * cs) as usize
    };
    assert!(m == 0 || k == 0 || last(m, k, rsa, csa) < a.len());
    assert!(k == 0 || n == 0 || last(k, n, rsb, csb) < b.len());
    assert!(m == 0 || n == 0 || last(m, n, rsc, 1) < c.len());
    let beta = if accumulate { 1.0 } else { 0.0 };
    // SAFETY: bounds verified above; slices do not alias (distinct borrows).
    unsafe {
        matrixmultiply::sgemm(
            m, k, n, 1.0,
            a.as_ptr(), rsa, csa,
            b.as_ptr(), rsb, csb,
            beta, c.as_mut_ptr(), rsc, 1,
        );
    }
}

/// `x[m×k] · w[k×n] + bias[n]` → new `m×n` buffer.
pub fn linear(x: &[f32], m: usize, k: usize, w: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    let n = w.len() / k;
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w.len(), k * n);
    let mut y = vec![0.0; m * n];
    gemm_strided(m, k, n, x, k as isize, 1, w, n as isize, 1, &mut y, n as isize, false);
    if let Some(b) = bias {
        add_row_bias(&mut y, b);
    }
    y
}

pub fn add_row_bias(y: &mut [f32], b: &[f32]) {
    for row in y.chunks_exact_mut(b.len()) {
        for (v, bb) in row.iter_mut().zip(b) {
            *v += bb;
        }
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    // ONNX Softplus = ln(1 + e^x); stable form.
    if x > 20.0 { x } else if x < -20.0 { x.exp() } else { x.exp().ln_1p() }
}

pub fn mish(x: &mut [f32]) {
    for v in x {
        *v *= softplus(*v).tanh();
    }
}

pub fn swish(x: &mut [f32]) {
    for v in x {
        *v *= 1.0 / (1.0 + (-*v).exp());
    }
}

pub fn sqr_relu(x: &mut [f32]) {
    for v in x {
        let r = v.max(0.0);
        *v = r * r;
    }
}

/// LayerNorm over rows of width `gamma.len()`. `beta = None` means the bias is dropped
/// (used by the post-LN logit lens).
pub fn layer_norm(x: &mut [f32], gamma: &[f32], beta: Option<&[f32]>, eps: f32) {
    let d = gamma.len();
    for row in x.chunks_exact_mut(d) {
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = row.iter().map(|&v| { let c = v as f64 - mean; c * c }).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            let n = ((*v as f64 - mean) * inv) as f32;
            *v = n * gamma[i] + beta.map_or(0.0, |b| b[i]);
        }
    }
}

/// Softmax over contiguous rows of width `w`.
pub fn softmax_rows(x: &mut [f32], w: usize) {
    for row in x.chunks_exact_mut(w) {
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
}

pub fn scale(x: &mut [f32], s: f32) {
    for v in x {
        *v *= s;
    }
}

pub fn add_into(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}
