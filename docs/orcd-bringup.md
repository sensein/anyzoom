# First run on ORCD (#10)

Measured on 2026-12-21 on the ORCD cluster, at commit `8775f46` (the script changes are in the pull request for #10). Slurm job ids are given for every measurement. All paths are relative to `$ANYZOOM_ROOT` (a directory on
BCS group flash scratch with others' access removed). Blocks written at this commit predate #3 to #9 and are not
suitable for training: the fill here is a test, and it was deleted afterwards.

**Status.** Directives 1 to 4, 6 (partly, see below), 7 and 8 are done. Directive 5 and 9 ran once on `8775f46`; both
are to be repeated after #9 and #8 merge (see "Still to do").

## Assumptions in the issue, and what was measured

| Assumption | Measured | Date | Job ids |
| --- | --- | --- | --- |
| `mit_data_transfer` accepts a 24 h, 16 CPU, 64 GB job and has outbound HTTPS | **CPU: no.** The partition allows 3 days and its nodes have 64 CPUs and 248 GB, but its QOS caps a job at **8 CPUs**; a 16-CPU job stayed pending with reason `QOSMaxCpuPerJobLimit`. 24 h, 8 CPUs, 64 GB runs. Outbound HTTPS works: 3.3 blocks/s (about 20 MB/s into the pool) with 16 fetch workers on 8 CPUs. `slurm/dtn_fetchd.sbatch` and `slurm/fill.sbatch` now request 8 CPUs. | 2026-12-21 | 33988418 (pending), 33988491 (ran) |
| Compute nodes can connect to the transfer node over TCP | **Yes.** Authenticated health check and a signed fetch served by the channel from a CPU node (9 ms), from an L40S node in a 6 h GPU partition (44 ms) and from an owned H100 partition (5 ms). The file queue was not needed. The preemptable GPU partition could not be tested: the check jobs stayed queued (priority) for over 40 minutes and were cancelled; they are repeated with the next fill. | 2026-12-21 | 33988572, 33988577, 33991851, 33991852 |
| Jobs can submit the transfer node job (`sbatch` within a job) | **Yes.** A training job that found no daemon submitted one itself (`anyzoom ensure-fetchd`) and the daemon started 2 s later. | 2026-12-21 | 33991052 (trainer), 33991104 (daemon) |
| `mit_preemptable,mit_normal_gpu` with L40S or H100 and 6 h | **L40S: yes**, in the 6 h GPU partition; one job started 7.6 min after submission (1 GPU, 8 CPUs, 32 GB). **H100: yes**, in an owned partition (11 s) and in the preemptable partition by `--plan` ("fits now"; actual start not measured). The 6 h GPU partition caps a user at **2 GPUs** (`MaxTRESPU gpu=2`): `slurm/train_multi.sbatch` asked for 4 there and would queue forever, so its default is now `mit_preemptable` only. | 2026-12-21 | 33990148, 33991052, 33991384, 33992587 |
| Up to 2 TB can be written on BCS group scratch | **Written: 82 GB at the peak** (cache 51 GB, pool 31 GB). The 2 TB ceiling was not approached and the quota was not tested; the group file system was 95 % full with 15 TB free. The ceiling is enforced by `anyzoom storage` (`max_bytes`). | 2026-12-21 | 33988491, 33991104 |
| Zarr copies in the ORCD DANDI mirror are out of date | **There are none.** All 3,929 Zarr assets of the pilot selection (3,919 in 000108, 9 in 001278, 1 in 000243) were checked: 0 current, 0 stale, 3,929 missing, because the mirror has no Zarr directory at all (blobs only). Every read goes through the fetch cache; `sources.use_mirror: auto` uses nothing. | 2026-12-21 | 33988143 (29 s) |

## Directives

1. **Storage and resources.** `orcd_storage.py` and `orcd_resources.py --gpus --idle` were run. BCS group scratch is
   writable with 15 TB free; personal scratch was at 73 % of its file limit, so the uv environment and cache were
   placed under the project directory on group scratch instead of the default personal-scratch location
   (`ANYZOOM_ENV`, `UV_CACHE_DIR` and `ANYZOOM_REPO` set in `~/.config/anyzoom/env.sh`; `slurm/env.sh` already honors
   them). `$ANYZOOM_ROOT` was created with `chmod o-rwx`.
2. **Scratch limit.** The uv environment is 5.5 GB (46,671 files, `du --apparent-size`) and the uv cache 6 MB with
   `UV_LINK_MODE=hardlink`; the checkout is 2 MB. `anyzoom storage` does not count them, so `configs/pilot.yaml` now
   has `max_bytes: 1.99TB` and `pool_bytes: 1.49TB` (10 GB kept back). The total stays below 2 TB:
   1.99 TB + 5.5 GB < 2 TB.
3. **Environment and mirror.** `scripts/orcd.sh env` built the environment in 107 s on a 4-CPU quick-test job
   (job 33987779; torch 2.16.0+cu132, zarr 3.4.2). Tests: 31 passed, 2 skipped (job 33990151, CPU). The mirror holds
   **0 Zarr assets** (job 33988143, table above).
4. **Transfer partition limits.** `scontrol show partition mit_data_transfer`: `MaxTime=3-00:00:00`, nodes with 64 CPUs
   and 248 GB, no per-node memory cap; `sacctmgr`: QOS `MaxTRES cpu=8` per job, 8 jobs submitted per user. The scripts
   were corrected (8 CPUs).
5. **Fetch.** `scripts/orcd.sh fetch` filled 23 shards (1,829 blocks, 12 GB) in about 10 min, 26 shards (2,028 blocks,
   13.5 GB) after the restart tests, and the daemon started by the autostart test brought the pool to 60 shards
   (4,678 blocks, 31 GB) in 12 min. Cancel, requeue and restart, all job 33988491:
   - `scancel -b -s USR1` (what the time limit sends): the job requeued itself and restarted 2 min later (Slurm's
     requeue back-off). It kept the cache (39 packs, 24,706 objects) and the pool and continued.
   - plain `scancel`: the filler sealed its shard and exited in 4 s; the job stayed cancelled (no requeue).
   - Filler rate at `8775f46`: 3.3 blocks/s. After #38, with the pool filler on `main` and `fetch_workers` 64 and
     128, each filler job measured 3.1 blocks/s over 600 blocks (jobs 33993661 and 33993663, which ran side by side on
     the same node), using 3.7 of 8 CPU cores on average and about 14 GB of memory. The fetch worker count made no
     difference at this rate, so the limit is not the number of connections. This is not the benchmark of #11.
   - Of 3,929 assets, 27 (0.7 %) cannot be opened; #39 now skips them.
6. **Channel check.** Done from a CPU node and from GPU partitions; see the table. A signed fetch through the
   channel succeeded and the daemon's request counter rose from 0 to 1; its file-queue counters (`queued`,
   `fallback`) stayed at 0.
7. **Autostart.** With the transfer job stopped, a training job submitted it on its own (table above). The wait for the
   pool was bounded: `data.pool_wait_s` (default 900 s, not part of the run identity) makes the trainer exit with
   code 4 when the pool has fewer than `data.min_pool_shards` shards, so the GPU is released. `train.sbatch` does not
   requeue code 4. Tested on an empty pool with `data.pool_wait_s=30`: exit 4 after 60 s (job 33991697, CPU).
8. **Placement.** `orcd_submit.py --plan` for 1 GPU (16 CPUs, 96 GB, 6 h): L40S: `mit_preemptable` and `mit_normal_gpu`
   fit now (L40S is not available in owned partitions); H100: an owned partition, then `mit_preemptable`. For 2 GPUs
   the same partitions fit. For 4 H100 the 6 h GPU partition is excluded (per-user cap of 2 GPUs). The test-only start
   estimates were pessimistic: days, where jobs actually started within 1 to 8 minutes. Defaults changed:
   `slurm/train_multi.sbatch` (`-p mit_preemptable`), `slurm/channel_check.sbatch` (runs the allocation guard on GPU
   nodes). `slurm/train.sbatch` keeps `mit_preemptable,mit_normal_gpu` with L40S.
9. **Smoke training**, with `configs/pilot.yaml` plus the new `configs/smoke_model.yaml` (the model and run section of
   `configs/smoke.yaml`, written with the pre-#42 keys `train.steps` and `train.batch_size`, since replaced by `train.samples` and `train.global_batch`; the full smoke config carries its own 20 GB storage budget, which a pool that is already
   larger would exceed):

   | Run | GPUs | Job | Result |
   | --- | --- | --- | --- |
   | 4,000 steps | 1 L40S | 33990148 | done, 96 s, about 425 samples/s, data wait 0.68 |
   | 4,000 steps | 1 H100 | 33991052 | done, 111 s, about 380 to 560 samples/s |
   | 30,000 steps, forced requeue | 1 H100 | 33991384 | `scancel -b -s USR1` at step 2,085: checkpoint, exit 3, requeued, restarted 2 min later, "resumed from step 2085", done at 30,000 |
   | 4,000 steps, forced requeue | 2 H100 | 33992587 | forced at step 1,757: checkpoint, requeued, "resumed from step 1757", done at 4,000; global batch 16 |

   These are correctness runs of a 0.4 M-parameter model with `num_workers: 0`; their samples/s are data-bound and are
   **not** throughput figures (#11). Every GPU job ran the allocation guard, which passed. A 2-GPU run on L40S was
   queued but cancelled to save the wait; the 2-GPU path is covered by the H100 run.

GPU time used: about 0.3 GPU-hours (measured from `sacct` elapsed time; estimate was under 2).

## Repeat on the final block format (main at `2242e86`, 2026-12-21)

The pool from the first run was deleted. Directives 5 and 9 were repeated from an empty pool, with a short fill only
(about 600 blocks), because a long fill waits for the benchmarks of #11 and for #14.

- **Fill, 8 CPUs, `configs/pilot.yaml`, new pool and empty mask store.** Both jobs ran side by side on one node.

  | `fetch_workers` | Blocks | Blocks/s | Pool bytes/s | CPU cores busy | Peak memory | Job |
  | --- | --- | --- | --- | --- | --- | --- |
  | 64 | 601 | 5.9 | about 24 MB/s | 4.5 of 8 | 7.7 GB | 33994657 |
  | 128 | 601 | 5.8 | about 24 MB/s | 4.8 of 8 | 8.2 GB | 33994658 |

  The rate grew from 4.1 blocks/s (first 100 blocks) to 5.9; the worker count made no difference. The rates are the
  wall time of the whole job (106 s, including the start). `anyzoom pool`: 5 shards, 625 blocks, 2.56 GB, 0 failed reads,
  555 / 25 / 45 blocks from DANDI:000108 / 000243 / 001278. `anyzoom storage`: 8.0 GB (cache 5.5 GB, pool 2.6 GB, masks
  and logs 11 MB). These are short, start-up dominated figures; the steady rate comes from `anyzoom bench fill` (#11).
- **Smoke training, `configs/smoke.yaml`, 200,000 samples, global batch 8, on the repeat pool.** Run stopped on one H100
  and resumed on two, with a forced requeue on two:

  | Step | Job | Result |
  | --- | --- | --- |
  | 1 H100, `scancel -s TERM` | 33994962 | checkpoint at step 1,883, exit 3, no requeue |
  | 2 H100, same config | 33995056 | "resumed from step 1883", global batch 8 = 2 x 1 x 4 |
  | forced requeue on 2 H100 (`scancel -b -s USR1`) | 33995056 | checkpoint at step 4,392, requeued, "resumed from step 4392" |
  | finish | 33995056 | done at step 25,000 (200,000 samples), exit 0 |

## Results after the first pilot fill and runs (2026-12-22)

All numbers measured on ORCD unless marked as an estimate.

- **Preemptable channel check: passed.** A signed fetch through the channel from an H100 in the preemptable GPU
  partition was served in 14 ms. This closes the open item of the table above.
- **Pool and pin.** The fill is finished and stopped. Pin `pilot-v1` (SHA-256
  `17c30e20d6a4c565865ea646bdf6f2677c0137bff18ec8a6bbc3207f6169a00d`): 2,411 shards, 307,696 blocks. Pool check:
  1,459 of 268,338 blocks (0.54 %) without data in dandi-000108, 1 in HiP-CT, none in dandi-000243; 1,169 completely
  blank blocks; 6,588 with misplaced strips; two specimen patterns excluded (16,835 and 2,022 blocks). The voxel-size
  scan kept 287,389 blocks, found 0 blocks with a wrong voxel size and 0 held-out blocks. The loader accepts 256,012
  blocks (127,797 slab, 58,485 cube, 69,730 plane). Validation set: 2,000 crops (932 / 334 / 734 by dataset). The index
  cache of a pin takes about 25 min to build at the first training start.
- **Fill rate.** Early fill rates matched the table above. Later in a long fill the rate fell without any change of
  our settings (the number of fetch workers made no difference); the cause was outside the project. Failed reads
  stayed below 1 % of the assets and are skipped.
- **Training was loader-bound.** The ViT-S run 1a on one H100 with 24 CPUs and 20 workers reached 771 samples/s with a
  data wait of 0.58; GPU memory 32.6 GB.
  - **Cause** (23 December, `scripts/orcd_tools/profile_loader.py`, `step_probe.py`): not the reads. 20 workers can make about
    2,600 samples/s, but the trainer needed 0.13 s per batch, on one thread, to put the parts of the workers together.
  - **Since then** workers write into page-locked buffers that they share with the trainer, and a thread copies the batches to
    the GPU ahead of time. On the same node type: 1,130 to 1,240 samples/s before, **2,070 after**, against 2,100 without any
    loader; GPU busy 57 % before, **97 to 98 %** after. 40 batches from step 70,000, and a restart in the middle of them, are the
    same bit by bit (`batch_hashes.py`).
- **Host memory** (measured before the loader change of #97, which drops blocks from the file cache after they are
  read). Process memory is flat (15 to 20 GB, shared 2.3 GB, mapped 2.8 GB). The file cache grew by about 13 GB per
  minute until it reached the Slurm memory limit, so the job accounting reported the limit as its peak. No leak. A job
  with a 96 GB limit was killed (signal 9); jobs with 200 GB stayed at the limit without a kill. Keep `--mem=200G` for
  the 24-CPU training jobs until a run has shown the new peak.
- **Partitions.** One 24-CPU job at a time runs for the user in the owned partitions (per-user CPU cap); a chain of
  dependent copies hits the per-user submit limit after three copies.
- **Verification.** `anyzoom verify` at `2ff20f9` found 0 different blocks of more than 6,200; at the later commit
  `abbac45` it found voxel differences below 0.01 % in blocks written at `df6c210`. Where two strips overlap, processors
  with and without AVX-512 round the blend differently, by 1 at most; since #78 `verify` counts this as `rounding`
  (see #10).

## Tools used during the pilot runs

`scripts/orcd_tools/` holds the small tools that the pilot runs needed, each with its usage at the top. All of them read
`$ANYZOOM_ROOT`; the ones that need a GPU or read many shards run in Slurm jobs, not in a login shell.

| Tool | Use |
| --- | --- |
| `diagnose_stats.py` | Compares checkpoints of a run on the same 256 validation crops: attention logits and entropy, norms of queries, keys and the residual stream, modulation values, weight norms, gradient norm per block, optimizer second moments, in bf16 and float32 (#26). |
| `diagnose_modulation.py` | Output of the shared modulation layer for every voxel size, level and modality of the validation crops. |
| `run_table.py`, `run_report.sh` | Table (and plot) of validation scores of runs `sw-*`; figures of one run. |
| `voxscan.py` | Voxel sizes, held-out specimens and suspicious metadata in a pinned list. |
| `loader_bench_commit.py`, `loader_bench_commits.sbatch` | Loader speed, memory and sample hashes at two commits on the same node. |
| `profile_loader.py` | Milliseconds of each step of a sample (read, decompress, crop, resample, augmentation), with many processes at once. |
| `step_probe.py` | Training steps with the real loader and model, without a run: samples/s with and without the loader, data wait, GPU use, memory. |
| `batch_hashes.py` | Hash of every batch of a run, to compare commits, numbers of workers, or a restart. |
| `train_mon.sbatch` | Wraps `slurm/train.sbatch` and logs the memory of the job's cgroup once a minute. |
| `watch_run.py` | Watches a run and says when to stop it (gradient alarm, validation rising, worse than a reference run, target reached). |

`tests/test_orcd_tools.py` tests the stop rules and the table.
