//! Parity tests against the Python reference (`reference/m0_reference.py`).
//!
//! Needs `artifacts/t82/weights.safetensors` and `fixtures/m0.*` (run the M0 script first).

use std::path::PathBuf;
use std::sync::OnceLock;

use gambit_engine::*;
use safetensors::SafeTensors;
use serde_json::Value;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn model() -> &'static Model {
    static M: OnceLock<Model> = OnceLock::new();
    M.get_or_init(|| {
        let bytes = std::fs::read(root().join("artifacts/t82/weights.safetensors"))
            .expect("run reference/m0_reference.py first to export weights");
        Model::new(Weights::from_safetensors(&bytes).unwrap())
    })
}

struct Fixtures {
    bytes: Vec<u8>,
    meta: Value,
}

fn fixtures() -> &'static Fixtures {
    static F: OnceLock<Fixtures> = OnceLock::new();
    F.get_or_init(|| Fixtures {
        bytes: std::fs::read(root().join("fixtures/m0.safetensors")).unwrap(),
        meta: serde_json::from_str(&std::fs::read_to_string(root().join("fixtures/m0.json")).unwrap()).unwrap(),
    })
}

impl Fixtures {
    fn get(&self, key: &str) -> Vec<f32> {
        let st = SafeTensors::deserialize(&self.bytes).unwrap();
        let t = st.tensor(key).unwrap_or_else(|_| panic!("fixture {key}"));
        t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }
    fn positions(&self) -> &Vec<Value> {
        self.meta["positions"].as_array().unwrap()
    }
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn legal(pos: &Value) -> Vec<usize> {
    pos["legal_idx"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect()
}

fn argmax_legal(logits: &[f32], legal: &[usize]) -> usize {
    *legal.iter().max_by(|&&a, &&b| logits[a].total_cmp(&logits[b])).unwrap()
}

fn check(name: &str, got: &[f32], want: &[f32], tol: f32, worst: &mut f32) {
    let e = max_abs(got, want);
    *worst = worst.max(e);
    assert!(e <= tol, "{name}: max abs error {e:.2e} > {tol:.0e}");
}

#[test]
fn forward_matches_reference() {
    let (m, f) = (model(), fixtures());
    let mut worst = [0.0f32; 4]; // activations, attention, logits, wdl
    for pos in f.positions() {
        let id = pos["id"].as_str().unwrap();
        let p = |k: &str| f.get(&format!("{id}/{k}"));
        let mut rec = Interventions::new().recording(&[
            Site::Embed, Site::AttnPattern(0), Site::AttnPattern(12),
            Site::ResidMid(0), Site::FfnHidden(14),
        ]);
        let (out, streams) = m.forward_with_streams(&p("planes"), &mut rec);
        let r = &rec.recorded;

        check(&format!("{id} embed"), &r[&Site::Embed], &p("embed"), 1e-4, &mut worst[0]);
        let want = p("resid_post");
        for j in 0..15 {
            check(&format!("{id} resid_post[{j}]"), &streams[j + 1], &want[j * 64 * 768..(j + 1) * 64 * 768], 2e-3, &mut worst[0]);
        }
        check(&format!("{id} L0 resid_mid"), &r[&Site::ResidMid(0)], &p("L0_resid_mid"), 1e-3, &mut worst[0]);
        check(&format!("{id} L14 ffn_hidden"), &r[&Site::FfnHidden(14)], &p("L14_ffn_hidden"), 5e-3, &mut worst[0]);
        check(&format!("{id} L0 pattern"), &r[&Site::AttnPattern(0)], &p("L0_attn_pattern"), 1e-4, &mut worst[1]);
        check(&format!("{id} L12 pattern"), &r[&Site::AttnPattern(12)], &p("L12_attn_pattern"), 1e-4, &mut worst[1]);
        check(&format!("{id} policy"), &out.policy_logits, &p("policy_logits"), 2e-3, &mut worst[2]);
        check(&format!("{id} wdl"), &out.wdl, &p("wdl"), 1e-4, &mut worst[3]);
        check(&format!("{id} mlh"), &[out.mlh], &p("mlh"), 1e-2, &mut worst[3]);

        let lg = legal(pos);
        assert_eq!(argmax_legal(&out.policy_logits, &lg), argmax_legal(&p("policy_logits"), &lg), "{id} top move");
    }
    eprintln!("max abs error  activations {:.2e}  attention {:.2e}  policy {:.2e}  wdl/mlh {:.2e}",
              worst[0], worst[1], worst[2], worst[3]);
}

#[test]
fn logit_lens_matches_reference() {
    let (m, f) = (model(), fixtures());
    let mut worst = 0.0f32;
    for pos in f.positions() {
        let id = pos["id"].as_str().unwrap();
        let want = f.get(&format!("{id}/lens_logits"));
        let want_wdl = f.get(&format!("{id}/lens_wdl"));
        let lg = legal(pos);
        let lens = m.lens_all(&f.get(&format!("{id}/planes")), &mut NoHooks);
        for (l, out) in lens.iter().enumerate() {
            let w = &want[l * 1858..(l + 1) * 1858];
            check(&format!("{id} lens[{l}] policy"), &out.policy_logits, w, 2e-3, &mut worst);
            check(&format!("{id} lens[{l}] wdl"), &out.wdl, &want_wdl[l * 3..(l + 1) * 3], 1e-3, &mut worst);
            assert_eq!(argmax_legal(&out.policy_logits, &lg), argmax_legal(w, &lg), "{id} lens[{l}] top move");
        }
    }
    eprintln!("lens max abs error {worst:.2e}");
}

/// The paper's Figure 1: Qxf1+ is top-1 at Layer 12 and lost in the full model.
#[test]
fn figure1_forgotten_puzzle() {
    let (m, f) = (model(), fixtures());
    let pos = f.positions().iter().find(|p| p["id"] == "ANklq").unwrap();
    let lg = legal(pos);
    let uci: Vec<&str> = pos["legal_uci"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let correct = lg[uci.iter().position(|&u| u == "h3f1").unwrap()];
    let lens = m.lens_all(&f.get("ANklq/planes"), &mut NoHooks);
    assert_eq!(argmax_legal(&lens[13].policy_logits, &lg), correct, "Layer 12 should find Qxf1+");
    assert_ne!(argmax_legal(&lens[15].policy_logits, &lg), correct, "Full model should miss it");
}

#[test]
fn interventions_behave() {
    let (m, f) = (model(), fixtures());
    let planes = f.get("62FeU/planes");
    let base = m.forward(&planes, &mut NoHooks);
    // An empty intervention list is the identity.
    let same = m.forward(&planes, &mut Interventions::new());
    assert_eq!(base.policy_logits, same.policy_logits);
    // Zeroing every head's output in layer 14 equals zeroing the attention z there.
    let all_heads: Vec<usize> = (0..24).collect();
    let a = m.forward(&planes, &mut Interventions::new().add(Site::AttnZ(14), Selection::heads(&all_heads), Op::Zero));
    let b = m.forward(&planes, &mut Interventions::new().add(Site::AttnZ(14), Selection::all(), Op::Zero));
    assert_eq!(a.policy_logits, b.policy_logits);
    assert!(max_abs(&a.policy_logits, &base.policy_logits) > 1e-3, "ablation should change the output");
}

/// Board encoding and move indexing in Rust reproduce `LeelaBoard` exactly.
#[test]
fn encoding_matches_reference() {
    let f = fixtures();
    for pos in f.positions() {
        let id = pos["id"].as_str().unwrap();
        let mut g = Game::from_fen(pos["start_fen"].as_str().unwrap()).unwrap();
        for m in pos["history_uci"].as_array().unwrap() {
            g.play_uci(m.as_str().unwrap()).unwrap();
        }
        assert_eq!(g.fen(), pos["fen"].as_str().unwrap(), "{id} replayed FEN");
        let want = f.get(&format!("{id}/planes"));
        let got = g.planes();
        let bad: Vec<usize> = (0..112).filter(|&p| got[p * 64..(p + 1) * 64] != want[p * 64..(p + 1) * 64]).collect();
        assert!(bad.is_empty(), "{id}: planes differ: {bad:?}");

        let mut want_moves: Vec<(String, usize)> = pos["legal_uci"].as_array().unwrap().iter()
            .zip(legal(pos))
            .map(|(u, i)| (u.as_str().unwrap().to_string(), i)).collect();
        let mut got_moves: Vec<(String, usize)> = g.legal_moves().into_iter().map(|m| (m.uci, m.index)).collect();
        want_moves.sort();
        got_moves.sort();
        assert_eq!(got_moves, want_moves, "{id}: legal moves / indices");
    }
}

/// Encoding on positions from random and scripted games (castling, en passant,
/// promotions incl. knight underpromotion, repetitions), all replayed from the start position.
#[test]
fn encoding_matches_reference_random_games() {
    let bytes = std::fs::read(root().join("fixtures/encoding.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let planes = st.tensor("planes").unwrap();
    let planes = planes.data();
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(root().join("fixtures/encoding.json")).unwrap()).unwrap();
    let cases = meta.as_array().unwrap();
    for (n, case) in cases.iter().enumerate() {
        let mut g = Game::startpos();
        for m in case["moves"].as_array().unwrap() {
            g.play_uci(m.as_str().unwrap()).unwrap();
        }
        let got = g.planes();
        let want = &planes[n * 112 * 64..(n + 1) * 112 * 64];
        let bad: Vec<usize> = (0..112).filter(|&p| (0..64).any(|s| got[p * 64 + s] != want[p * 64 + s] as f32)).collect();
        assert!(bad.is_empty(), "case {n} ({:?}): planes differ {bad:?}", g.fen());

        let mut want_moves: Vec<(String, u64)> = case["legal_uci"].as_array().unwrap().iter()
            .zip(case["legal_idx"].as_array().unwrap())
            .map(|(u, i)| (u.as_str().unwrap().to_string(), i.as_u64().unwrap())).collect();
        let mut got_moves: Vec<(String, u64)> = g.legal_moves().into_iter().map(|m| (m.uci, m.index as u64)).collect();
        want_moves.sort();
        got_moves.sort();
        assert_eq!(got_moves, want_moves, "case {n} ({}): legal moves / indices", g.fen());
    }
    eprintln!("{} encoding cases match", cases.len());
}

/// The paper's L12H12 ablation and a residual-stream addition, written as JSON specs with
/// real square names, match the nnsight reference (ANklq: P(Qxf1+) 5.8% → 1.0%).
#[test]
fn spec_interventions_match_reference() {
    let m = model();
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(root().join("fixtures/interventions.json")).unwrap()).unwrap();
    let pos = fixtures().positions().iter().find(|p| p["id"] == "ANklq").unwrap();
    let mut g = Game::from_fen(pos["start_fen"].as_str().unwrap()).unwrap();
    for mv in pos["history_uci"].as_array().unwrap() {
        g.play_uci(mv.as_str().unwrap()).unwrap();
    }
    let floats = |k: &str| -> Vec<f32> { fx[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect() };
    let run = |spec: Value| {
        let spec: Spec = serde_json::from_value(spec).unwrap();
        let mut iv = spec.interventions(true).unwrap(); // Black to move in ANklq
        m.forward(&g.planes(), &mut iv).policy_logits
    };

    let base = run(serde_json::json!({}));
    assert!(max_abs(&base, &floats("base_logits")) < 2e-3);

    let abl = run(serde_json::json!({"interventions": [{
        "site": {"kind": "attn_pattern", "layer": 12},
        "select": {"heads": [12], "query": [fx["first_target"]], "keys": [fx["third_target"]]},
        "op": {"op": "zero"}}]}));
    let e = max_abs(&abl, &floats("l12h12_logits"));
    assert!(e < 2e-3, "L12H12 ablation: {e:.2e}");

    let add = run(serde_json::json!({"interventions": [{
        "site": {"kind": "resid_post", "layer": 13},
        "select": {"squares": [fx["add_square"]]},
        "op": {"op": "add", "vector": fx["add_vector"], "alpha": fx["add_alpha"]}}]}));
    let e2 = max_abs(&add, &floats("add_logits"));
    assert!(e2 < 2e-3, "residual add: {e2:.2e}");

    // Through the analysis API: P(Qxf1+) at Full drops from 5.8% to 1.0%.
    let p_correct = |spec: Value| {
        let a = analyze(m, &g, &serde_json::from_value(spec).unwrap()).unwrap();
        let i = a.moves.iter().position(|mv| mv.uci == "h3f1").unwrap();
        a.readouts[15].probs[i]
    };
    let before = p_correct(serde_json::json!({}));
    let after = p_correct(serde_json::json!({"interventions": [{
        "site": {"kind": "attn_pattern", "layer": 12},
        "select": {"heads": [12], "query": ["f1"], "keys": ["d1"]}, "op": {"op": "zero"}}]}));
    eprintln!("ANklq P(Qxf1+): {before:.3} -> {after:.3} with L12H12 f1->d1 ablated (errors {e:.1e}, {e2:.1e})");
    assert!((before - 0.058).abs() < 1e-3 && (after - 0.010).abs() < 1e-3);
}
