# Latent Gambit

A browser lab for the paper *The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead
in a Chess-Playing Neural Network* (arXiv 2508.21380). Read Leela's move choice after every layer,
change the network (attention entries, heads, sublayers, residual stream) and read it again.
See `plan.md` for goals, tiers and milestones.

## Layout

- `reference/` Python scripts that use the paper's code (`leela-logit-lens/`, not included) to
  export weights and write test fixtures.
- `engine/` Rust engine: T82 forward pass, hook sites, interventions, logit lens, board encoding.
- `engine-wasm/` WebAssembly bindings used by the web app's worker.
- `web/` the web app.
- `fixtures/` reference outputs the engine is tested against.

## Run it

```sh
# 1. Weights + fixtures (needs leela-logit-lens/ with its Figshare files and venv)
leela-logit-lens/.venv/bin/python reference/m0_reference.py
# 2. Check the engine against the reference
cargo test -p gambit-engine --release
# 3. Build the browser engine and start the app
./build-wasm.sh
cd web && npm install && npm run dev   # http://localhost:5173
```

License: GPL-3.0-or-later (the Leela weights and the paper's code are GPL-3.0).
