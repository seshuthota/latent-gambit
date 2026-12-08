// Engine worker: owns the WASM module and the model. The UI only ever sees small JSON results.
import init, { Lab, position_info } from "./wasm/gambit_wasm.js";
import type { ToWorker, FromWorker } from "./protocol";

const MODEL_URL = "/models/t82.safetensors";
const CACHE = "latent-gambit-models-v1";

let lab: Lab | null = null;
const ready = init();

const post = (m: FromWorker) => (self as unknown as Worker).postMessage(m);

async function fetchWeights(): Promise<Uint8Array> {
  // Cache Storage needs no permission; it can be evicted, in which case we download again.
  let cache: Cache | null = null;
  try {
    cache = await caches.open(CACHE);
    const hit = await cache.match(MODEL_URL);
    if (hit) {
      post({ type: "progress", loaded: 1, total: 1, cached: true });
      return new Uint8Array(await hit.arrayBuffer());
    }
  } catch {
    cache = null;
  }
  const res = await fetch(MODEL_URL);
  if (!res.ok || !res.body) throw new Error(`Model download failed (${res.status} ${res.statusText}).`);
  const total = Number(res.headers.get("content-length")) || 0;
  const buf = new Uint8Array(total || 400_000_000);
  const reader = res.body.getReader();
  let loaded = 0;
  let last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf.set(value, loaded);
    loaded += value.length;
    if (loaded - last > 4_000_000) {
      last = loaded;
      post({ type: "progress", loaded, total, cached: false });
    }
  }
  const bytes = buf.subarray(0, loaded);
  if (cache) {
    try {
      await cache.put(MODEL_URL, new Response(bytes.slice(), { headers: { "content-type": "application/octet-stream" } }));
    } catch {
      /* storage full or unavailable: keep going without caching */
    }
  }
  return bytes;
}

self.onmessage = async (ev: MessageEvent<ToWorker>) => {
  const msg = ev.data;
  await ready;
  try {
    switch (msg.type) {
      case "position": {
        post({ type: "position", id: msg.id, info: JSON.parse(position_info(msg.fen ?? undefined, msg.moves.join(" "))) });
        break;
      }
      case "load": {
        if (lab) return post({ type: "ready", ms: 0 });
        const t0 = performance.now();
        const bytes = await fetchWeights();
        post({ type: "progress", loaded: 1, total: 1, cached: true, parsing: true });
        lab = new Lab(bytes);
        post({ type: "ready", ms: performance.now() - t0 });
        break;
      }
      case "analyze": {
        if (!lab) throw new Error("Load the model first.");
        lab.reset(msg.fen ?? undefined, msg.moves.join(" "));
        if (msg.forgetHistory) lab.forget_history();
        const t0 = performance.now();
        const analysis = JSON.parse(lab.analyze(JSON.stringify(msg.spec)));
        post({ type: "analysis", id: msg.id, analysis, ms: performance.now() - t0 });
        break;
      }
    }
  } catch (e) {
    post({ type: "error", id: "id" in msg ? msg.id : undefined, message: e instanceof Error ? e.message : String(e) });
  }
};
