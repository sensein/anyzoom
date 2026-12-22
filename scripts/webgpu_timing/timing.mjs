// Time and parity of exported graphs (`anyzoom export`) with ONNX Runtime Web. Used by the browser page and, for a check
// without a browser, by Node (run.mjs).

const ARRAYS = { float32: Float32Array, int64: BigInt64Array };

const median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];

/** The test case of a graph as tensors: { name: ort.Tensor }. `load(path)` returns an ArrayBuffer. */
async function tensors(ort, load, graph, names) {
  const out = {};
  for (const n of names) {
    const { file, shape, type } = graph.test[n];
    out[n] = new ort.Tensor(type, new ARRAYS[type](await load(file)), shape);
  }
  return out;
}

/**
 * Create a session, run it once (shaders are compiled then) and `runs` more times, and compare with PyTorch.
 * Times include the copy of the inputs to the device and of all outputs back.
 */
export async function timeGraph(ort, load, graph, { ep, runs = 20 }) {
  const row = { file: graph.file, case: graph.case, precision: graph.precision, ep };
  try {
    const bytes = new Uint8Array(await load(graph.file));
    const feeds = await tensors(ort, load, graph, graph.inputs);
    const want = await tensors(ort, load, graph, graph.outputs);
    const t0 = performance.now();
    const session = await ort.InferenceSession.create(bytes, { executionProviders: [ep] });
    const t1 = performance.now();
    let out = await session.run(feeds);
    const t2 = performance.now();
    const times = [];
    for (let i = 0; i < runs; i++) {
      const t = performance.now();
      out = await session.run(feeds);
      times.push(performance.now() - t);
    }
    let worst = 0;
    for (const n of graph.outputs) {
      const a = out[n].data;
      const b = want[n].data;
      for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
    }
    await session.release();
    const ms = median(times);
    Object.assign(row, { input: graph.test[graph.inputs[0]].shape, load_ms: +(t1 - t0).toFixed(1), first_ms: +(t2 - t1).toFixed(1) });
    Object.assign(row, { median_ms: +ms.toFixed(2), max_ms: +Math.max(...times).toFixed(2), runs, difference: worst });
  } catch (e) {
    row.error = String(e?.message ?? e).slice(0, 400);
  }
  return row;
}

/** Tiles and seconds for a view of w x h voxels in plane, when a tile covers `side` voxels and an eighth on each side overlaps. */
export function perView(ms, side, { w = 1600, h = 900 } = {}) {
  const halo = Math.round(side / 8);
  const core = side - 2 * halo;
  const tiles = Math.ceil(w / core) * Math.ceil(h / core);
  return { view: [h, w], halo, tiles, seconds: +((tiles * ms) / 1000).toFixed(2) };
}

/** Voxels per side in plane of the test case of a network graph. */
export function sideOf(graph) {
  return graph.crop ? graph.crop[2] : graph.grid[2] * graph.patch[2];
}
