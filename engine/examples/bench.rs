//! Rough CPU timing: `cargo run -p gambit-engine --release --example bench`
use gambit_engine::*;
use std::time::Instant;

fn main() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let t = Instant::now();
    let bytes = std::fs::read(root.join("artifacts/t82/weights.safetensors")).unwrap();
    let m = Model::new(Weights::from_safetensors(&bytes).unwrap());
    println!("load: {:.2?}", t.elapsed());
    let planes = vec![0.0f32; 112 * 64];
    m.forward(&planes, &mut NoHooks); // warm-up
    let n = 10;
    let t = Instant::now();
    for _ in 0..n { m.forward(&planes, &mut NoHooks); }
    println!("forward: {:.1} ms/position (single thread)", t.elapsed().as_secs_f64() * 1e3 / n as f64);
    let t = Instant::now();
    for _ in 0..n { m.lens_all(&planes, &mut NoHooks); }
    println!("forward + 16-layer lens: {:.1} ms/position", t.elapsed().as_secs_f64() * 1e3 / n as f64);
}
