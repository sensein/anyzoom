// Time exported encoders with ONNX Runtime Web in headless Chromium (WebGPU and WASM), or in Node (WASM only).
//
//   npm install --prefix DIR onnxruntime-web@1.31.1 playwright && npx --prefix DIR playwright install chromium
//   node scripts/webgpu_timing/run.mjs EXPORT_DIR [--deps DIR] [--gpu hw|swiftshader] [--eps webgpu,wasm] [--runs 20]
//        [--node] [--out FILE.json]
//
// EXPORT_DIR is the output of `anyzoom export`. The result holds, for each graph and provider: load time, first run, median
// of the next runs, difference from PyTorch, which nodes ran on the CPU, and the time of a view. It names the GPU and the
// browser and no host. Browser flags and the way to read the node placement follow scripts/onnx_webgpu_placement.mjs in
// sensein/allineate (Apache-2.0).
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { perView, sideOf, timeGraph } from './timing.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const flag = (name, fallback) => (argv.includes(name) ? argv[argv.indexOf(name) + 1] : fallback);
const dir = path.resolve(argv[0]);
const modules = path.join(path.resolve(flag('--deps', '.')), 'node_modules');
const runs = Number(flag('--runs', '20'));
const inNode = argv.includes('--node');
const eps = inNode ? ['wasm'] : flag('--eps', 'webgpu,wasm').split(',');
const mode = flag('--gpu', 'hw');
const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8'));
const version = (name) => JSON.parse(fs.readFileSync(path.join(modules, name, 'package.json'), 'utf8')).version;
const result = {
  date: new Date().toISOString(), model: manifest.model, encoder_params: manifest.encoder_params, torch: manifest.torch,
  'onnxruntime-web': version('onnxruntime-web'), gpu: process.env.GPU_NAME ?? '', cpu: os.cpus()[0]?.model, rows: [],
};

function add(graph, row) {
  if (graph.kind === 'network' && row.median_ms) row.per_view = perView(row.median_ms, sideOf(graph));
  result.rows.push(row);
  console.log(JSON.stringify(row));
}

async function runInNode() {
  const ort = await import(pathToFileURL(path.join(modules, 'onnxruntime-web/dist/ort.node.min.mjs')));
  ort.env.wasm.numThreads = 1;
  const load = async (f) => new Uint8Array(fs.readFileSync(path.join(dir, f))).buffer;
  for (const graph of manifest.graphs) add(graph, await timeGraph(ort, load, graph, { ep: 'wasm', runs }));
}

async function runInBrowser() {
  const { chromium } = await import(pathToFileURL(path.join(modules, 'playwright/index.mjs')));
  const types = { '.mjs': 'text/javascript', '.wasm': 'application/wasm' };
  const roots = { '/ort/': path.join(modules, 'onnxruntime-web/dist'), '/export/': dir, '/js/': HERE };
  const server = http.createServer((req, res) => {
    const url = decodeURIComponent(req.url.split('?')[0]);
    const root = Object.keys(roots).find((r) => url.startsWith(r));
    const file = root && path.resolve(roots[root], url.slice(root.length));
    if (url === '/') {
      res.writeHead(200, { 'content-type': 'text/html' });
      res.end('<!doctype html><title>timing</title>');
    } else if (file?.startsWith(roots[root] + path.sep) && fs.existsSync(file)) {
      res.writeHead(200, { 'content-type': types[path.extname(file)] ?? 'application/octet-stream' });
      fs.createReadStream(file).pipe(res);
    } else {
      res.writeHead(404).end();
    }
  });
  await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
  const args = ['--no-sandbox', '--headless=new', '--enable-unsafe-webgpu', '--enable-features=Vulkan,UnsafeWebGPU',
    '--disable-vulkan-surface', '--ignore-gpu-blocklist', '--enable-precise-memory-info'];
  args.push(...(mode === 'swiftshader'
    ? ['--use-vulkan=swiftshader', '--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']
    : ['--use-angle=vulkan']));
  const browser = await chromium.launch({ args, headless: true });
  result.browser = `Chromium ${browser.version()}`;
  try {
    for (const ep of eps) {
      for (const graph of manifest.graphs) {
        const page = await browser.newPage(); // a new page each time, so that memory and shaders are those of one graph
        const placement = [];
        page.on('console', (m) => /placed on|Node\(s\) placed|VerifyEachNode/.test(m.text()) && placement.push(m.text().slice(0, 2000)));
        await page.goto(`http://127.0.0.1:${server.address().port}/`);
        const r = await page.evaluate(async ({ graph, ep, runs }) => {
          const ort = await import('/ort/ort.webgpu.bundle.min.mjs');
          const { timeGraph } = await import('/js/timing.mjs');
          ort.env.wasm.wasmPaths = '/ort/';
          const load = async (f) => (await fetch('/export/' + f)).arrayBuffer();
          const adapter = await navigator.gpu?.requestAdapter();
          const info = adapter && { vendor: adapter.info?.vendor, architecture: adapter.info?.architecture,
            description: adapter.info?.description, 'shader-f16': adapter.features.has('shader-f16') };
          let buffers = 0;
          let peak = 0;
          if (ep === 'webgpu' && adapter) { // bytes in WebGPU buffers, which the browser does not report itself
            const create = GPUDevice.prototype.createBuffer;
            GPUDevice.prototype.createBuffer = function (d) {
              const b = create.call(this, d);
              buffers += d.size;
              peak = Math.max(peak, buffers);
              const destroy = b.destroy.bind(b);
              let live = true;
              b.destroy = () => { if (live) buffers -= d.size; live = false; destroy(); };
              return b;
            };
            ort.env.logLevel = 'verbose';
            try {
              const s = await ort.InferenceSession.create('/export/' + graph.file, { executionProviders: [ep], logSeverityLevel: 0 });
              await s.release();
            } catch { /* the timed session below reports the error */ }
            ort.env.logLevel = 'warning';
            peak = buffers;
          }
          const row = await timeGraph(ort, load, graph, { ep, runs });
          return { info, row: { ...row, ...(ep === 'webgpu' ? { webgpu_buffers_mb: +(peak / 1e6).toFixed(1) } : {}) } };
        }, { graph, ep, runs });
        result.adapter = r.info;
        add(graph, { ...r.row, ...(placement.length ? { placement } : {}) });
        await page.close();
      }
    }
  } finally {
    await browser.close();
    server.close();
  }
}

await (inNode ? runInNode() : runInBrowser());
if (argv.includes('--out')) fs.writeFileSync(flag('--out'), JSON.stringify(result, null, 1) + '\n');
