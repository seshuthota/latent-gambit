//! Precompute layer readouts for the web app's puzzle set (Tier 1: no model download).
//! `cargo run -p gambit-engine --release --example precompute`
use gambit_engine::*;
use serde_json::{json, Value};

fn main() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let bytes = std::fs::read(root.join("artifacts/t82/weights.safetensors")).unwrap();
    let model = Model::new(Weights::from_safetensors(&bytes).unwrap());
    let puzzles: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(root.join("web/public/data/puzzles.json")).unwrap()).unwrap();
    let round = |x: f32| (x * 1e4).round() / 1e4;
    let mut out = serde_json::Map::new();
    for p in &puzzles {
        let mut g = Game::from_fen(p["start_fen"].as_str().unwrap()).unwrap();
        for m in p["history"].as_array().unwrap() {
            g.play_uci(m.as_str().unwrap()).unwrap();
        }
        let a = analyze(&model, &g, &Spec::default()).unwrap();
        let readouts: Vec<Value> = a.readouts.iter().map(|r| json!({
            "label": r.label,
            "probs": r.probs.iter().map(|&x| round(x)).collect::<Vec<_>>(),
            "wdl": r.wdl.map(round),
            "mlh": round(r.mlh),
        })).collect();
        out.insert(p["id"].as_str().unwrap().to_string(), json!({
            "fen": a.fen, "black_to_move": a.black_to_move, "moves": a.moves, "readouts": readouts }));
    }
    let path = root.join("web/public/data/lens.json");
    std::fs::write(&path, serde_json::to_string(&out).unwrap()).unwrap();
    println!("{} puzzles -> {} ({} KB)", out.len(), path.display(), std::fs::metadata(&path).unwrap().len() / 1024);
}
