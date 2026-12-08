This is a much more interesting experiment than building a generic WASM benchmark.

I'd approach it as an **interactive chess research laboratory**: a chess game running entirely in the browser, with Leela Chess Zero (Lc0) running alongside it, allowing us to inspect the model's decisions while playing.

The important distinction is that we shouldn't just build a chessboard with an engine attached. We should build an environment where we can investigate the model's behaviour.

There are three things I'd want to achieve:

1. Play chess against Leela in real time.
2. Observe its evaluation and decision-making as the position changes.
3. Run controlled experiments to understand how its neural network behaves.

## **1. What the application could look like**

[Introducing Maia Platform v1\<!-- --> – Maia Chess](https://images.openai.com/static-rsc-4/o_3Y4cDXrw7nZo6Yeh44vmEJLBGnAzkVEdNbI_TBNrmHvMihdnXRp1cXxMHw0THpvVuQL37Kf31KwRyavdgmWgH26ra0rYzb6QmcSW1AMWX1mQn_8iCF1Asde7WlQZs8ssRtKP8B35kPEKPoHQ1SwmOJr2gTeGT3V_s6aU68pL4?purpose=inline)

[maiachess.com](https://www.maiachess.com/blog/platform-v1?utm_source=chatgpt.com)

I'd divide the application into four areas:

- **Chessboard:** Interactive game, legal moves, undo, FEN and PGN.
- **Engine panel:** Leela's suggested move, evaluation, principal variation and search progress.
- **Network panel:** Neural network inference information and policy outputs.
- **Experiment panel:** Position setup, controlled tests, parameters and benchmark results.

For example, you make a move and immediately see how Leela responds.

You can also pause the game, change the position, modify search settings and compare the model's outputs.

## **2. One important architectural decision: two modes of Leela**

This is essential because of the paper we're studying:

**The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network.**&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.alphaxiv.org\&sz=32)

alphaXiv



The paper studies the T82-768x15x24h transformer policy network, particularly how its intermediate representations can contain a correct chess solution that gets overridden by later layers.

It uses the network without MCTS search for its core interpretability experiments.

So I would build two distinct execution modes.

Mode A

**Interactive chess engine**

[Nibbler: an Lc0 GUI | Leela Chess Zero](https://images.openai.com/static-rsc-4/DttNS1uMk7qCXQs7dSFd-J7nrgWMbxtzlvKs8us8L7txaPnjkpQR1ULBCBBOu4j4tsYPIowSnscfl71zyi_QYLpb3SafEc6RLAu6EvPVJzaPkNib2nxPzka_l22H5q7CzLupbv8U_lDAAIg-71THy8lKJcrqhAHMxbdVUFUobPM?purpose=inline)

[lczero.org](https://lczero.org/blog/2019/06/nibbler-lc0-gui/?utm_source=chatgpt.com)

- Play against Leela.
- Run MCTS search.
- Display candidate moves and evaluations.
- Observe how additional search changes its decision.

Mode B

**Neural network observatory**

[Attentions II Jian Li Tsinghua University Seq 2](https://images.openai.com/static-rsc-4/uZ2V7V4gcKImzKZnLGrl1GmX0IMhH3FpxjIlwKYIe9pNxqJ_l8XiSMKQuk6D6OhntpKNuXNvoVh58MILsbJXLFto459IPb6NvLtsguJVmtl54SbnWG_yd4xLAPlEj_0hpnbxU-mWGqNXvm0yBa7uomOF00DUd-WTP6PXvUUSBYk?purpose=inline)

[slidetodoc.com](https://slidetodoc.com/attentions-ii-jian-li-tsinghua-university-seq-2/?utm_source=chatgpt.com)

- Execute a single forward pass.
- Display policy predictions at every layer.
- Observe when the correct move emerges.
- Track when and why the final policy changes.
- Visualize attention heads and intermediate activations.

Mode B is the scientifically important one. Mode A gives us a natural way to interact with chess positions and explore how search changes the result.

We should never confuse the MCTS-selected move with the raw policy network's argmax. They are different outputs.

## **3. How I'd architect the browser application**

## **Leela research laboratory**

**Chess interface**

Board · Move history · FEN · Position editor

**Lc0 search**

MCTS · Policy · Value

**Transformer inspector**

15 layers · 24 heads · Activations

**Browser compute layer**

Rust / C++ → WASM · WebGPU · Web Workers

**Local device hardware**

CPU · GPU · Memory

One design principle: keep the research instrumentation separate from the chess engine interface. We want to be able to inspect intermediate tensors without compromising the normal game loop.

## **4. There is a shortcut: existing projects we should study first**

I found something particularly useful: browser-based Lc0 implementations already exist.

[EngineBattle: A Comprehensive Streaming, Testing and Analysis Tool for Lc0 Users | Leela Chess Zero](https://images.openai.com/static-rsc-4/1TRv_pYNqT90YoZf_L7rQde3VavqZ90zgjUY0Ba2T0oxzfIXoQXcx0zEMOV_rqpEGRqfYUwW7tlMtTiDiKRIbGpdeO6brgE8PNZ83EN6nTgDmg-3gDvW-fIOA-9q1PLUPNzCNKkCYkjx-IFIk_1LYXg8yzZedpVDNgb7cCQPPD8?purpose=inline)

**0x88**

Study first

A browser chess engine laboratory supporting Lc0, Stockfish and other engines. Uses WebGPU for neural inference and WASM for classical engines. Its Lc0 implementation exports networks to browser-compatible formats and uses its own PUCT search.

[GitHub repository](https://github.com/manthedan/0x88?utm_source=chatgpt.com) · [Live application](https://0x88.app/?utm_source=chatgpt.com)

[aijs.rocks - Leela Chess Zero](https://images.openai.com/static-rsc-4/aN46t7m_krS87j-vUr6lG5Uka0suKiUPVhIRhQ2m3tmAXqXroMxY4-0sTgISTJ5UeoMxfUQtI9B8MTkJmv1wXMwjU5PkBdctUAH0AfoXqtzrv4xllesmUK-qXX6lXdw6Okr5d3epS9vv8vgBd_rtncjpl1zAt0dr6fM7IvTtMf4?purpose=inline)

**play-lc0**

Runs Lc0-family networks through ONNX Runtime Web, using WebGPU with WASM fallback. Includes experimental transformer models, including T82.

[GitHub repository](https://github.com/hunterchen7/play-lc0?utm_source=chatgpt.com)

[Releases · LeelaChessZero/lc0 · GitHub](https://images.openai.com/static-rsc-4/gjgf3MiRUlZS8SOQp7xiTZfM05fS-HMPaq8BBOqgmdsz_rUC-bVPnmxd55mSGWpQH630rQgSLqYOwmjcff2EpzlRwk3bZ8hzdiJxqjnL6NvZLg3ARae6iQXkSA1uar0Td-jNrX8vIs-_7MxbEcQroaQB4dXM2wELUuXCcE16MGQ?purpose=inline)

**Official Lc0 WASM development**

Interestingly, Lc0's own 2026 Google Summer of Code ideas include developing a JavaScript/WebAssembly backend. The project acknowledges that earlier prototypes weren't productionized.

[Official development proposal](https://draft.lczero.org/contribute/gsoc/2026/?utm_source=chatgpt.com)

This is encouraging: we're not trying to prove browser-based chess inference is possible. We're trying to build something that existing implementations don't focus on: a mechanistic interpretability laboratory.

## **5. The actual implementation plan**

I'd divide this into four milestones.

1. **Milestone 1 — Get the model running in the browser**
   - Clone the paper's repository.
   - Obtain the exact T82 model and ONNX weights.
   - Run inference using ONNX Runtime Web.
   - Start with WebGPU, implement WASM fallback.
   - Verify predictions against the original Python implementation.

   Deliverable: browser-based single-position inference.
2. **Milestone 2 — Build the chess environment**
   - Interactive chessboard.
   - Position editor and puzzle loading.
   - Live model inference after every move.
   - Top-k policy predictions.
   - Compare predicted moves with actual played moves.

   Deliverable: playable chess application with live neural inference.
3. **Milestone 3 — Mechanistic interpretability**
   - Extract intermediate activations.
   - Reconstruct layer-wise policy predictions.
   - Visualize attention patterns.
   - Identify where correct moves emerge and disappear.
   - Display forgotten-puzzle behavior.

   Deliverable: interactive neural network observatory.
4. **Milestone 4 — Controlled research experiments**
   - Compare unsteered and steered outputs.
   - Modify residual-stream activations.
   - Compare different steering strengths.
   - Measure changes in policy distributions.
   - Export experimental results.

   Deliverable: browser-based experimental platform for reproducing and extending the paper.

## **6. One technical detail I want us to get right**

The paper's T82 model has approximately:

| Component          | Configuration               |
| ------------------ | --------------------------- |
| Transformer layers | 15                          |
| Attention heads    | 24                          |
| Hidden dimension   | 768                         |
| Board tokens       | 64                          |
| Architecture       | Post-LN encoder transformer |

The browser implementation needs to expose more than the final model output.

We need the intermediate residual-stream representations and the ability to apply the policy head at different layers.

That probably means modifying the ONNX graph or building an instrumented inference representation. Simply loading the original ONNX model and requesting its final output won't give us everything required.

The model is also substantial: one existing browser implementation lists the T82 ONNX artifact at approximately 361 MB, with an estimated 2.4 GB GPU memory requirement.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



I would keep model inference inside a Web Worker and send only the necessary results to the UI. We should avoid transferring large activation tensors unnecessarily.

## **7. Let's start with the research code, not the chessboard**

Here's the repository I want us to use as our starting point:

**hartigel/leela-logit-lens**

Original research implementation

## **Iterative inference / Leela logit lens**

Contains the model setup, puzzle evaluation, logit-lens experiments, notebooks and reproduction scripts.

Open GitHub repository Open research models and datasets

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

My recommendation is to begin by reproducing one position from the paper in Python, then reproduce precisely the same inference in the browser.

That gives us a reference implementation against which we can validate every browser-side result.

**The end goal should be something quite distinctive:** make a move on a chessboard, watch the neural network process the position, and literally see a winning move emerge in an intermediate layer, only to disappear in the final prediction.

That's the experiment I'd want this application to make possible. 
