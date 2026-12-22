# Encoder timing in the browser

The encoders of the pilot run on WebGPU far within the 60 s that the viewer allows for a view. Measured on 22 December 2026 with
random weights at commit `458c28e` ([issue 20](https://github.com/sensein/anyzoom/issues/20)), because the time does not depend on
the weights.

**Setup.** One NVIDIA L40S (adapter: vendor `nvidia`, architecture `lovelace`), headless Chromium 160 with WebGPU,
`onnxruntime-web` 1.31.1, fp32, one tile of 1,024 tokens per call, median of 20 calls.

| Encoder | Tile (voxels) | Patch | Time per tile | Tiles for a view of 900 x 1600 | Time per view | GPU buffers | Largest difference to PyTorch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ViT-S | 1 x 256 x 256 | 1 x 8 x 8 | 14.7 ms | 45 | 0.66 s | 208 MB | 4.4e-6 |
| ViT-S | 16 x 128 x 128 | 4 x 8 x 8 | 19.8 ms | 170 | 3.4 s | 209 MB | 4.5e-6 |
| ViT-S | 80 x 80 x 80 | 8 x 8 x 8 | 16.5 ms | 405 | 6.7 s | 211 MB | 4.5e-6 |
| ViT-B | 1 x 256 x 256 | 1 x 8 x 8 | 23.4 ms | 45 | 1.1 s | 578 MB | 5.6e-6 |
| ViT-B | 16 x 128 x 128 | 4 x 8 x 8 | 24.4 ms | 170 | 4.2 s | 579 MB | 6.1e-6 |
| ViT-B | 80 x 80 x 80 | 8 x 8 x 8 | 26.4 ms | 405 | 10.7 s | 581 MB | 5.5e-6 |

Tiles overlap by a quarter. The graph of the rotary tables and the modulation takes 6.0 ms (ViT-S) or 7.7 ms (ViT-B) and is run once
per voxel size.

- **Compared with the present viewer model:** the 5.5 M parameter U-Net takes 87 ms per 16 x 128 x 128 tile on the same kind of GPU
  ([pretraining-plan.md](pretraining-plan.md)).
- **Half precision was not measured.** The adapter does not offer `shader-f16`, and every fp16 graph stops at its first cast.
  The browser path uses fp32 unless the adapter has this feature.
- **Operators on the CPU:** 60 of 952 nodes, all `Slice` and `Concat`.
- **Without WebGPU** (WASM on the CPU): about 2 s per tile for ViT-S and 6 s for ViT-B, too slow for a view.

**Limits.** This is a data-center GPU. A laptop GPU is slower, and the memory of ViT-B may exceed what it offers. The times are for
the encoder; the decoder comes on top. Distillation and the viewer are the subject of issue 32.

Repeat with `anyzoom export` and `scripts/webgpu_timing/run.mjs` (see the README).
