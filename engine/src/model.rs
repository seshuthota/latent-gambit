//! T82 forward pass (CPU reference) with hook sites and the paper's post-LN logit lens.

use crate::hooks::{Hooks, Site};
use crate::ops::*;
use crate::weights::*;

/// Model outputs for one position.
#[derive(Clone, Debug)]
pub struct Output {
    /// Raw policy logits over Lc0's 1858 move indices (not legal-masked).
    pub policy_logits: Vec<f32>,
    /// Win / draw / loss probabilities from the side to move's perspective.
    pub wdl: [f32; 3],
    /// Moves-left head.
    pub mlh: f32,
}

/// Residual stream recorded during a forward pass: `streams[0]` is the embedding,
/// `streams[i + 1]` is the output of encoder layer `i` (after `ln2`).
pub type Streams = Vec<Vec<f32>>;

pub struct Model {
    pub w: Weights,
}

impl Model {
    pub fn new(w: Weights) -> Self {
        Model { w }
    }

    /// Full forward pass. Hooks can read or modify every site.
    pub fn forward(&self, planes: &[f32], hooks: &mut dyn Hooks) -> Output {
        let x = self.run_body(planes, hooks, None);
        self.heads(&x)
    }

    /// Forward pass that also returns the residual stream entering each lens readout.
    /// Interventions applied by `hooks` propagate into the recorded streams.
    pub fn forward_with_streams(&self, planes: &[f32], hooks: &mut dyn Hooks) -> (Output, Streams) {
        let mut streams = Vec::with_capacity(N_LAYERS + 1);
        let x = self.run_body(planes, hooks, Some(&mut streams));
        (self.heads(&x), streams)
    }

    /// Post-LN logit lens (paper's main method, `LeelaLogitLens.forward`), for every
    /// readout `0..=15`: 0 = Input, `i + 1` = "Layer i", 15 = Full.
    pub fn lens_all(&self, planes: &[f32], hooks: &mut dyn Hooks) -> Vec<Output> {
        let (_, streams) = self.forward_with_streams(planes, hooks);
        (0..=N_LAYERS).map(|l| self.lens(&streams[l], l)).collect()
    }

    /// Readout at `layer_idx` from the residual stream entering layer `layer_idx`.
    ///
    /// Every layer `j ≥ layer_idx` has its attention and FFN sublayers (incl. biases) zeroed,
    /// keeps DeepNorm alpha scaling and LN gains, and drops LN biases, so each reduces to
    /// `x → γ₂·norm(α·γ₁·norm(α·x))`.
    pub fn lens(&self, stream: &[f32], layer_idx: usize) -> Output {
        let mut x = stream.to_vec();
        for layer in &self.w.layers[layer_idx..] {
            scale(&mut x, layer.alpha_in);
            layer_norm(&mut x, &layer.ln1.gamma, None, layer.ln1.eps);
            scale(&mut x, layer.alpha_out);
            layer_norm(&mut x, &layer.ln2.gamma, None, layer.ln2.eps);
        }
        self.heads(&x)
    }

    fn run_body(&self, planes: &[f32], hooks: &mut dyn Hooks, mut rec: Option<&mut Streams>) -> Vec<f32> {
        let mut x = self.embed(planes);
        hooks.visit(Site::Embed, &mut x);
        if let Some(r) = rec.as_deref_mut() {
            r.push(x.clone());
        }
        for j in 0..N_LAYERS {
            x = self.layer(j, &x, hooks);
            if let Some(r) = rec.as_deref_mut() {
                r.push(x.clone());
            }
        }
        x
    }

    /// Input planes `[112 × 8 × 8]` → token embeddings `[64 × 768]`.
    pub fn embed(&self, planes: &[f32]) -> Vec<f32> {
        assert_eq!(planes.len(), PLANES * TOKENS, "expected 112×8×8 input planes");
        let w = &self.w;
        // Transpose to tokens × planes and append the 64-dim positional encoding.
        let width = PLANES + TOKENS;
        let mut inp = vec![0.0; TOKENS * width];
        for s in 0..TOKENS {
            let row = &mut inp[s * width..(s + 1) * width];
            for c in 0..PLANES {
                row[c] = planes[c * TOKENS + s];
            }
            row[PLANES..].copy_from_slice(&w.pos_encoding[s * TOKENS..(s + 1) * TOKENS]);
        }
        let mut x = linear(&inp, TOKENS, width, &w.embed.w, Some(&w.embed.b));
        mish(&mut x);
        for i in 0..x.len() {
            x[i] = x[i] * w.gate_mul[i] + w.gate_add[i];
        }
        x
    }

    /// One encoder layer: Smolgen attention + squared-ReLU FFN, post-LN with DeepNorm.
    pub fn layer(&self, j: usize, x: &[f32], hooks: &mut dyn Hooks) -> Vec<f32> {
        let l = &self.w.layers[j];
        let q = linear(x, TOKENS, D, &l.q.w, Some(&l.q.b));
        let k = linear(x, TOKENS, D, &l.k.w, Some(&l.k.b));
        let v = linear(x, TOKENS, D, &l.v.w, Some(&l.v.b));

        // scores[h, i, k] = <q_i^h, k_k^h> · scale + smolgen[h, i, k]
        let hw = TOKENS * TOKENS;
        let mut scores = vec![0.0; HEADS * hw];
        for h in 0..HEADS {
            let o = h * D_HEAD;
            gemm_strided(
                TOKENS, D_HEAD, TOKENS,
                &q[o..], D as isize, 1,
                &k[o..], 1, D as isize,
                &mut scores[h * hw..], TOKENS as isize,
                false,
            );
        }
        let smol = self.smolgen(l, x);
        for i in 0..scores.len() {
            scores[i] = scores[i] * l.qk_scale + smol[i];
        }
        softmax_rows(&mut scores, TOKENS);
        hooks.visit(Site::AttnPattern(j), &mut scores);

        // z[i, h*32 + d] = Σ_k pattern[h, i, k] · v[k, h*32 + d]
        let mut z = vec![0.0; TOKENS * D];
        for h in 0..HEADS {
            let o = h * D_HEAD;
            gemm_strided(
                TOKENS, TOKENS, D_HEAD,
                &scores[h * hw..], TOKENS as isize, 1,
                &v[o..], D as isize, 1,
                &mut z[o..], D as isize,
                false,
            );
        }
        hooks.visit(Site::AttnZ(j), &mut z);

        let mut attn = linear(&z, TOKENS, D, &l.o.w, Some(&l.o.b));
        hooks.visit(Site::AttnOut(j), &mut attn);

        let mut mid = attn;
        for (m, xi) in mid.iter_mut().zip(x) {
            *m += l.alpha_in * xi;
        }
        layer_norm(&mut mid, &l.ln1.gamma, Some(&l.ln1.beta), l.ln1.eps);
        hooks.visit(Site::ResidMid(j), &mut mid);

        let mut hid = linear(&mid, TOKENS, D, &l.ffn1.w, Some(&l.ffn1.b));
        sqr_relu(&mut hid);
        hooks.visit(Site::FfnHidden(j), &mut hid);
        let mut ffn = linear(&hid, TOKENS, D_FFN, &l.ffn2.w, Some(&l.ffn2.b));
        hooks.visit(Site::FfnOut(j), &mut ffn);

        let mut post = ffn;
        for (p, m) in post.iter_mut().zip(&mid) {
            *p += l.alpha_out * m;
        }
        layer_norm(&mut post, &l.ln2.gamma, Some(&l.ln2.beta), l.ln2.eps);
        hooks.visit(Site::ResidPost(j), &mut post);
        post
    }

    /// Smolgen: position-dependent attention biases `[24 × 64 × 64]` generated from the board.
    fn smolgen(&self, l: &Layer, x: &[f32]) -> Vec<f32> {
        let c = linear(x, TOKENS, D, &l.smol_compress, None); // 64×32 → flat 2048
        let mut s1 = linear(&c, 1, 2048, &l.smol_dense1.w, Some(&l.smol_dense1.b));
        swish(&mut s1);
        layer_norm(&mut s1, &l.smol_ln1.gamma, Some(&l.smol_ln1.beta), l.smol_ln1.eps);
        let mut s2 = linear(&s1, 1, 256, &l.smol_dense2.w, Some(&l.smol_dense2.b));
        swish(&mut s2);
        layer_norm(&mut s2, &l.smol_ln2.gamma, Some(&l.smol_ln2.beta), l.smol_ln2.eps);
        linear(&s2, HEADS, 256, &self.w.smolgen_w, None) // 24 × 4096
    }

    /// Policy, value and moves-left heads on a final residual stream `[64 × 768]`.
    pub fn heads(&self, x: &[f32]) -> Output {
        Output { policy_logits: self.policy(x), wdl: self.value(x), mlh: self.moves_left(x) }
    }

    pub fn policy(&self, x: &[f32]) -> Vec<f32> {
        let w = &self.w;
        let mut d = linear(x, TOKENS, D, &w.pol_dense1.w, Some(&w.pol_dense1.b));
        mish(&mut d);
        let q = linear(&d, TOKENS, D, &w.pol_q.w, Some(&w.pol_q.b));
        let k = linear(&d, TOKENS, D, &w.pol_k.w, Some(&w.pol_k.b));

        // raw[from*64 + to] for normal moves, then 192 promotion logits.
        let mut raw = vec![0.0; 4096 + 192];
        gemm_strided(TOKENS, D, TOKENS, &q, D as isize, 1, &k, 1, D as isize, &mut raw[..4096], TOKENS as isize, false);
        scale(&mut raw[..4096], w.pol_scale);

        // Promotion offsets from the rank-8 keys: pk[t, c] for target file t, channel c.
        let pk = linear(&k[56 * D..], 8, D, &w.pol_promotion, None); // 8 × 4
        for f in 0..8 {
            for t in 0..8 {
                let base = raw[(48 + f) * TOKENS + 56 + t];
                for p in 0..3 {
                    raw[4096 + f * 24 + t * 3 + p] = base + pk[t * 4 + p] + pk[t * 4 + 3];
                }
            }
        }
        w.mapping.iter().map(|&i| raw[i as usize]).collect()
    }

    pub fn value(&self, x: &[f32]) -> [f32; 3] {
        let w = &self.w;
        let mut e = linear(x, TOKENS, D, &w.val_embed.w, Some(&w.val_embed.b));
        mish(&mut e);
        let mut h = linear(&e, 1, 2048, &w.val_dense1.w, Some(&w.val_dense1.b));
        mish(&mut h);
        let mut o = linear(&h, 1, 128, &w.val_dense2.w, Some(&w.val_dense2.b));
        softmax_rows(&mut o, 3);
        [o[0], o[1], o[2]]
    }

    pub fn moves_left(&self, x: &[f32]) -> f32 {
        let w = &self.w;
        let mut e = linear(x, TOKENS, D, &w.mlh_embed.w, Some(&w.mlh_embed.b));
        mish(&mut e);
        let mut h = linear(&e, 1, 512, &w.mlh_dense1.w, Some(&w.mlh_dense1.b));
        mish(&mut h);
        let mut o = linear(&h, 1, 128, &w.mlh_dense2.w, Some(&w.mlh_dense2.b));
        mish(&mut o);
        o[0]
    }
}
